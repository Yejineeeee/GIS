# -*- coding: utf-8 -*-
"""CPU 검증기를 빠르게 하는 두 방법을 지금 설정과 비교한다.

    python tools/vlm_speedup_test.py run A   # 지금 설정 (mmproj f16, 사진 먼저)
    python tools/vlm_speedup_test.py run B   # mmproj Q8_0, 사진 먼저
    python tools/vlm_speedup_test.py run C   # mmproj f16, 질문 먼저 + 프롬프트 캐시
    python tools/vlm_speedup_test.py speed A B C   # 같은 코어 4개에서 차례로 시간만 잰다
    python tools/vlm_speedup_test.py report

정해 둔 것 (재기 전에 고정)
- 사진, 박스, 자르는 법, 질문, 확률 읽는 법은 tools/vlm_gguf_compare.py verify 와 같다 (평가셋 탐지 177개)
- llama-server 는 스레드 4, GPU 끔, 서버 프로세스를 논리 코어 4개에 묶는다
- 채택 기준: 문턱 0.7 에서 연기 남김 130/131 이상, 헛탐지 거름 38/46 이상, AUC 가 A 보다 0.01 넘게 낮지 않을 것.
  셋 다 지키면서 1회 시간(중앙값)이 줄면 채택 후보로 본다
- 기존 결과 파일(results/model_size_verify_3b.jsonl)은 건드리지 않고 runs/vlm_speedup/ 에 새로 쓴다
"""
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from vlm_gguf_compare import N_PROBS, VERIFY_PROMPT, auc, b64, crop_det, fixed, p_yes, post  # noqa: E402

L = Path(os.environ.get("LLAMA_CPU_DIR", Path.home() / "llama_cpu"))  # llama.cpp 실행 파일과 모델 폴더
MODEL = L / "models/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
MMPROJ = {"f16": L / "models/mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf",
          "q8": L / "models/q8test/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"}
CFG = {"A": ("f16", "image_first"), "B": ("q8", "image_first"), "C": ("f16", "text_first")}
CORES = {"A": [0, 1, 2, 3], "B": [4, 5, 6, 7], "C": [8, 9, 10, 11]}
PORT = {"A": 8101, "B": 8102, "C": 8103}
OUT = ROOT / "runs/vlm_speedup"
DETS = ROOT / "runs/verify_real/verify_real.jsonl"
IMAGES = ROOT / "data/eval_100/images/eval"


def start(name, cores, port):
    mm, _ = CFG[name]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    log = open(OUT / f"server_{name}_{port}.log", "w")
    srv = subprocess.Popen([str(L / "bin/llama-server.exe"), "-m", str(MODEL), "--mmproj", str(MMPROJ[mm]),
                            "-t", "4", "-tb", "4", "-c", "4096", "-np", "1", "-ngl", "0", "--port", str(port)],
                           stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(300):
        try:
            psutil.Process(srv.pid).cpu_affinity(cores)
            if b"ok" in urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read():
                return srv
        except Exception:
            time.sleep(1)
    raise RuntimeError("server did not start")


def ask(port, img, mode):
    pic = {"type": "image_url", "image_url": {"url": b64(img)}}
    txt = {"type": "text", "text": VERIFY_PROMPT}
    content = [pic, txt] if mode == "image_first" else [txt, pic]
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "top_k": 1,
            "cache_prompt": mode == "text_first", "max_tokens": 1, "logprobs": True, "top_logprobs": N_PROBS}
    t0 = time.perf_counter()
    d = post(f"http://127.0.0.1:{port}", "/v1/chat/completions", body)
    return d, round(time.perf_counter() - t0, 3)


def crops(limit=None):
    from PIL import Image
    disk = {fixed(p.name): p for p in IMAGES.glob("*.jpg")}
    n = 0
    for r in (json.loads(l) for l in open(DETS, encoding="utf-8")):
        name = fixed(r["image"])
        img = Image.open(disk[name]).convert("RGB")
        for d in r["dets"]:
            yield name, r["positive"], d, crop_det(img, d["bbox"], min_side=max(160, img.size[0] // 6))
            n += 1
            if limit and n >= limit:
                return


def run(name, out, limit=None, cores=None, port=None):
    OUT.mkdir(parents=True, exist_ok=True)
    cores, port = cores or CORES[name], port or PORT[name]
    # 중간에 끊겨도 이어서 돈다(이미 잰 사진과 박스는 건너뛴다)
    done = set()
    if Path(out).exists():
        done = {(r["image"], r["j"]) for r in (json.loads(l) for l in open(out, encoding="utf-8"))}
    srv = start(name, cores, port)
    peak = 0
    try:
        with open(out, "a", encoding="utf-8") as fo:
            for i, (img_name, pos, d, cr) in enumerate(crops(limit)):
                if (img_name, d["j"]) in done:
                    continue
                res, sec = ask(port, cr, CFG[name][1])
                p, mass = p_yes(res)
                peak = max(peak, psutil.Process(srv.pid).memory_info().rss)
                t = res.get("timings", {})
                fo.write(json.dumps({"cfg": name, "image": img_name, "positive": pos, "j": d["j"], "smoke": d["smoke"],
                                     "p_yes": None if p is None else round(p, 4), "mass": mass, "sec": sec,
                                     "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
                                     "cache_n": t.get("cache_n"), "peak_gb": round(peak / 2 ** 30, 2)},
                                    ensure_ascii=False) + "\n")
                fo.flush()
                print(name, i + 1, round(sec, 2), "초", p, flush=True)
    finally:
        srv.kill()
        srv.wait()


def summary(path):
    R = [json.loads(l) for l in open(path, encoding="utf-8")]
    pos = [r["p_yes"] or 0 for r in R if r["smoke"]]
    neg = [r["p_yes"] or 0 for r in R if not r["smoke"]]
    keep = sum(p >= .7 for p in pos)
    drop = sum(p < .7 for p in neg)
    sec = [r["sec"] for r in R]
    return {"n": len(R), "auc": round(auc(pos, neg), 3), "keep": f"{keep}/{len(pos)}", "drop": f"{drop}/{len(neg)}",
            "sec_med": round(statistics.median(sec), 2), "peak_gb": max(r["peak_gb"] for r in R)}


def main():
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], OUT / f"acc_{sys.argv[2]}.jsonl")
    elif cmd == "speed":
        for name in sys.argv[2:]:
            run(name, OUT / f"speed_{name}.jsonl", limit=30, cores=[0, 1, 2, 3], port=8109)
    elif cmd == "report":
        for kind in ("acc", "speed"):
            for name in CFG:
                p = OUT / f"{kind}_{name}.jsonl"
                if p.exists():
                    print(kind, name, CFG[name], summary(p))


if __name__ == "__main__":
    main()
