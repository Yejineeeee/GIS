# -*- coding: utf-8 -*-
"""CLIP 탐침이 먼저 보고 애매한 것만 VLM 이 보는 2단계를 저장된 점수로 잰다. 새 GPU 계산은 새 장소 CLIP 특징뿐이다.

    python tools/clip_cascade.py

정해 둔 것 (재기 전에 고정)
- CLIP 점수는 tools/clip_probe.py 의 선형 탐침(학습 조각 2,025개, C=0.01)
- 애매한 구간은 0.2 ~ 0.8. CLIP 이 0.8 이상이면 연기, 0.2 미만이면 헛탐지, 그 사이는 VLM P(예) 0.7
- 0.1~0.9, 0.3~0.7 은 흔들림을 보려는 참고값
- 평가셋은 이미 여러 번 쓴 세트라 이 결과로 설정을 고르지 않는다. 새 장소(헛탐지 141개)는 같은 설정으로 한 번
- 시간은 CLIP 0.25초 + VLM 을 부른 비율 x 11.9초 로 어림한다 (파이프라인 실측 아님)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
from clip_probe import D, load, vec  # noqa: E402
from hardneg_probe import Logit, summarize, test_rows  # noqa: E402

OLD = ROOT / "runs" / "hardneg"


def rd(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def cascade(c, v, lo, hi):
    use = (c >= lo) & (c < hi)
    return np.where(use, (v >= .7).astype(float), (c >= hi).astype(float)), use


def show(tag, rows, q, use=None):
    r = summarize(rows, q, .5)
    if use is not None:
        r["VLM 호출"] = f"{use.mean():.0%}"
        r["평균 시간(어림)"] = f"{.25 + use.mean() * 11.9:.1f}초"
    print(tag, json.dumps(r, ensure_ascii=False))
    return r


def main():
    import torch
    from PIL import Image
    y = np.array([r["smoke"] for r in rd(OLD / "train.jsonl")], int)
    F = np.load(D / "feat_clip.npz")
    clf = Logit(.01).fit(F["train"], y)
    rep = {}
    for s in ("eval", "mix150"):
        rows = test_rows(s)
        c, v = clf.proba(F[s]), np.array([r["p_old"] for r in rows])
        rep[s] = {"VLM": show(f"{s} VLM 0.7", rows, (v >= .7).astype(float)), "CLIP": show(f"{s} CLIP 0.5", rows, c)}
        for lo, hi in ((.2, .8), (.1, .9), (.3, .7)):
            q, use = cascade(c, v, lo, hi)
            rep[s][f"{lo}~{hi}"] = show(f"{s} 2단계 {lo}~{hi}", rows, q, use)
    # 새 장소 (헛탐지만)
    nw = rd(ROOT / "runs/lora_verifier/newplace.jsonl")
    P = {r["id"]: r["p"] for r in rd(ROOT / "runs/lora_verifier/test/score_base.jsonl") if r["set"] == "newplace"}
    m, pr = load("clip", "cuda")
    X = []
    with torch.inference_mode():
        for k in range(0, len(nw), 32):
            im = [Image.open(r["png"]).convert("RGB") for r in nw[k:k + 32]]
            X.append(vec(m.get_image_features(**pr(images=im, return_tensors="pt").to("cuda"))).float().cpu().numpy())
    c, v = clf.proba(np.concatenate(X)), np.array([P[r["id"]] for r in nw])
    q, use = cascade(c, v, .2, .8)
    for k in ("구름", "굴뚝연기", "안개연무"):
        i = np.array([r["kind"] == k for r in nw])
        rep[f"새 장소 {k}"] = {"n": int(i.sum()), "VLM": int((v[i] < .7).sum()), "CLIP": int((c[i] < .5).sum()), "2단계": int((q[i] < .5).sum())}
        print("새 장소", k, rep[f"새 장소 {k}"])
    print("새 장소 VLM 호출", f"{use.mean():.0%}")
    json.dump(rep, open(D / "cascade.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
