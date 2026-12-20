# -*- coding: utf-8 -*-
"""VLM 에게 연기가 시작되는 지점을 직접 점으로 찍게 한다 (WBS 4.7 ① 보충).

4.7 ① 은 우리가 사진에 그린 십자 중에서 고르게 했고(번호 고르기, 예/아니오, 둘씩 비교)
모두 신호가 없었다(docs/vlm_base_pick.md, tools/vlm_pick_pair.py). 십자와 글자를 읽는 일
자체가 공개 소형 모델에 어렵다는 보고가 있어(SoM-LLaVA), 표시를 읽게 하지 않고
Qwen2.5-VL 이 학습한 좌표 출력(point_2d, bbox_2d)을 그대로 쓴다.

    python tools/vlm_point_base.py
    python tools/vlm_point_base.py --report-only

묻는 방식
    point_en   연기가 땅에서 피어오르기 시작하는 지점을 점으로 (영어)
    point_ko   같은 질문 (한국어)
    origin_ko  "발화 지점"을 점으로 (한국어)
    bbox_en    연기 전체를 상자로. 상자 아래 변의 가운데를 시작 지점으로 본다

모델이 낸 좌표는 모델에 들어간 크기 기준이라 원본 크기로 되돌린다.

재는 것
    직접  찍은 점을 그대로 지도 좌표로 바꿨을 때 정답과의 거리
    맞춤  찍은 점에서 가장 가까운 탐지 후보(tools/pick_base.py)를 골랐을 때 그 후보의 오차
지금 방식(conf 최고 탐지), 후보 중 최선과 나란히 본다.
"""
import argparse
import json
import math
import re
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "geo"))
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))

PROMPTS = {
    "point_en": "Point to the spot on the ground where the smoke starts rising. "
                "Output its point coordinates in JSON format.",
    "point_ko": "연기가 땅에서 피어오르기 시작하는 지점을 점으로 표시하라. 점의 좌표를 JSON 형식으로 출력하라.",
    "origin_ko": "발화 지점을 점으로 표시하라. 점의 좌표를 JSON 형식으로 출력하라.",
    "bbox_en": "Locate the smoke plume in the image and output its bbox coordinates in JSON format.",
}


def meters(la1, lo1, la2, lo2):
    R = 6378137.0
    dy = math.radians(la2 - la1) * R
    dx = math.radians(lo2 - lo1) * R * math.cos(math.radians(la1))
    return math.hypot(dx, dy)


def parse(raw, kind):
    """모델 출력에서 (x, y) 를 꺼낸다. 못 꺼내면 None."""
    nums = None
    m = re.search(r'"(?:point_2d|point)"\s*:\s*\[([^\]]+)\]', raw)
    b = re.search(r'"(?:bbox_2d|bbox)"\s*:\s*\[([^\]]+)\]', raw)
    try:
        if kind == "bbox" and b:
            x1, y1, x2, y2 = [float(v) for v in b.group(1).split(",")[:4]]
            return (x1 + x2) / 2, max(y1, y2), [x1, y1, x2, y2]
        if m:
            x, y = [float(v) for v in m.group(1).split(",")[:2]]
            return x, y, None
        if b:                                   # 점을 물었는데 상자로 답한 경우
            x1, y1, x2, y2 = [float(v) for v in b.group(1).split(",")[:4]]
            return (x1 + x2) / 2, max(y1, y2), [x1, y1, x2, y2]
        nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", raw)]
        if kind == "bbox" and len(nums) >= 4:
            return (nums[0] + nums[2]) / 2, max(nums[1], nums[3]), nums[:4]
        if len(nums) >= 2:
            return nums[0], nums[1], None
    except ValueError:
        pass
    return None


class Pointer:
    def __init__(self):
        import torch
        from vlm_pick import Picker
        self.torch = torch
        self.p = Picker()

    def ask(self, image, text, max_new_tokens=96):
        msg = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
        inp = self.p.processor.apply_chat_template(
            msg, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(self.p.model.device)
        _, gh, gw = inp["image_grid_thw"][0].tolist()
        with self.torch.inference_mode():
            o = self.p.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        raw = self.p.processor.decode(o[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return raw, (gw * 14, gh * 14)             # 모델에 들어간 (너비, 높이)


def run(a, frames, out):
    from PIL import Image
    from transform import to_position
    from sim_terrain import SimTerrain, sim_paths
    ter = SimTerrain(str(sim_paths()[1])) if sim_paths()[1].is_file() else None
    done = set()
    if out.is_file():
        done = {(r["prompt"], r["image"]) for r in map(json.loads, open(out, encoding="utf-8"))}
    pt = Pointer()
    with open(out, "a", encoding="utf-8") as fo:
        for fr in frames:
            img = Image.open(Path(a.frames) / fr["image"]).convert("RGB")
            meta = json.load(open((Path(a.frames) / fr["image"]).with_suffix(".json"), encoding="utf-8"))
            W, H = img.size
            for name in a.prompts:
                if (name, fr["image"]) in done:
                    continue
                t0 = time.perf_counter()
                raw, (mw, mh) = pt.ask(img, PROMPTS[name])
                got = parse(raw, "bbox" if name.startswith("bbox") else "point")
                rec = {"prompt": name, "image": fr["image"], "raw": raw[:300], "model_size": [mw, mh],
                       "ms": round((time.perf_counter() - t0) * 1000), "ok": got is not None}
                if got:
                    x, y = got[0] * W / mw, got[1] * H / mh
                    rec.update(x=round(x, 1), y=round(y, 1), inside=bool(0 <= x <= W and 0 <= y <= H))
                    if got[2]:
                        rec["box"] = [round(got[2][0] * W / mw, 1), round(got[2][1] * H / mh, 1),
                                      round(got[2][2] * W / mw, 1), round(got[2][3] * H / mh, 1)]
                    xc, yc = min(max(x, 0), W), min(max(y, 0), H)
                    try:
                        pos, _ = to_position(meta, {"bbox": [xc, yc, 0, 0], "score": 1.0}, dem=ter)
                        rec["direct_err_m"] = round(meters(pos["lat"], pos["lon"],
                                                           fr["truth"]["fire_lat"], fr["truth"]["fire_lon"]), 1)
                    except ValueError:
                        rec["direct_err_m"] = None          # 수평선 위
                    near = min(fr["candidates"], key=lambda c: (c["x"] - x) ** 2 + (c["y"] - y) ** 2)
                    rec.update(snap_err_m=near["err_m"],
                               snap_px=round(math.hypot(near["x"] - x, near["y"] - y), 1))
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fo.flush()
            print(fr["image"], flush=True)


def report(frames, out):
    recs = [json.loads(l) for l in open(out, encoding="utf-8")]
    by = {f["image"]: f for f in frames}
    multi = {f["image"] for f in frames if len(f["candidates"]) >= 2}

    def line(name, v):
        v = [e for e in v if e is not None]
        if not v:
            return f"    {name:22} 값 없음"
        return (f"    {name:22} {len(v):2}장  평균 {st.mean(v):6.1f}m  중앙값 {st.median(v):6.1f}m  "
                f"100m 넘음 {sum(e > 100 for e in v)}장")

    for scope, keep in (("사진 전체", set(by)), ("후보 2개 이상", multi)):
        fs = [by[k] for k in by if k in keep]
        print(f"\n== {scope} ({len(fs)}장) ==")
        print(line("지금(conf 최고)", [f["now_err_m"] for f in fs]))
        print(line("후보 중 최선", [min(c["err_m"] for c in f["candidates"]) for f in fs]))
        for name in sorted({r["prompt"] for r in recs}):
            rs = [r for r in recs if r["prompt"] == name and r["image"] in keep]
            ok = [r for r in rs if r["ok"]]
            print(f"  [{name}] 답을 읽음 {len(ok)}/{len(rs)}, 화면 안 {sum(r.get('inside', False) for r in ok)}, "
                  f"한 번 {st.median(r['ms'] for r in rs):.0f}ms" if rs else f"  [{name}] 없음")
            print(line("직접(찍은 점 그대로)", [r.get("direct_err_m") for r in ok]))
            print(line("맞춤(가까운 후보)", [r.get("snap_err_m") for r in ok]))
            # 답을 못 읽은 사진은 지금 방식으로 대신했을 때
            fill = [(next((r["snap_err_m"] for r in ok if r["image"] == f["image"]), None) or f["now_err_m"])
                    if any(r["image"] == f["image"] for r in ok) else f["now_err_m"] for f in fs]
            print(line("맞춤, 못 읽으면 지금 방식", fill))
            best = sum(r["snap_err_m"] == min(c["err_m"] for c in by[r["image"]]["candidates"]) for r in ok)
            print(f"    가까운 후보가 후보 중 최선인 사진: {best}/{len(ok)}")
    print("\n출력 예")
    for name in sorted({r["prompt"] for r in recs}):
        r = next(r for r in recs if r["prompt"] == name)
        print(f"  [{name}] {r['raw'][:120]!r}")


def main():
    ap = argparse.ArgumentParser(description="연기 시작 지점을 VLM 이 직접 점으로 (4.7 ① 보충)")
    ap.add_argument("--cands", default="runs/pick_all/candidates.jsonl")
    ap.add_argument("--frames", default="sim/frames")
    ap.add_argument("--out", default="runs/point_base/points.jsonl")
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    frames = [json.loads(l) for l in open(ROOT / a.cands, encoding="utf-8")]
    if a.limit:
        frames = frames[: a.limit]
    a.frames = str(ROOT / a.frames)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    print("사진", len(frames), "장", flush=True)
    if not a.report_only:
        run(a, frames, out)
    report(frames, out)


if __name__ == "__main__":
    main()
