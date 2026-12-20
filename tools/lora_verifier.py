# -*- coding: utf-8 -*-
"""후보 검증기(Qwen2.5-VL-3B, 4bit)를 LoRA 로 학습해 본다.

    python tools/lora_verifier.py prep                    # Pyro-SDIS 에서 조각 만들기 (탐지기)

정한 것 (시험하기 전에 고정)
- 질문, 조각 자르기, 4bit 설정은 지금 검증기와 같다
- 문턱은 0.5 (학습 때 연기/헛탐지 가중치를 같게 맞춘다). 지금 검증기는 0.7
- 저장본은 AI Hub 검증 장소의 AUC 로만 고른다. Pyro-SDIS 검증 카메라는 고르는 데 쓰지 않는다
- 성공 기준(평가셋): 연기 남김 126/131 이상, 헛탐지 거름 43/46 이상, 연기 사진 속 다른 곳 38/40 이상
"""
import argparse
import collections
import io
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))

OUT = ROOT / "runs" / "lora_verifier"
OLD = ROOT / "runs" / "hardneg"
PYRO = ROOT / "data" / "pyro_sdis" / "data"
EVAL_EVERY = 400


def read(f):
    return [json.loads(l) for l in open(f, encoding="utf-8")]


def write(f, rows):
    with open(f, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")


def site(camera):
    """카메라 이름 끝의 방향 숫자를 뗀다. 같은 탑의 다른 방향은 한 장소로 본다."""
    return camera.rsplit("-", 1)[0] if camera.rsplit("-", 1)[-1].isdigit() else camera


def cmd_prep(a):
    import polars as pl
    from PIL import Image
    from detect import Detector
    from vlm_client import crop_det
    from vlm_verify_real import iou, inside
    crops = OUT / "pyro_crops"
    crops.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "_frame.jpg"
    lf = pl.scan_parquet([str(p) for p in sorted(PYRO.glob("*.parquet"))])
    meta = lf.select("annotations", "image_name", "camera", "date").collect().with_row_index("i")
    rng = random.Random(0)
    neg = [r for r in meta.iter_rows(named=True) if not (r["annotations"] or "").strip()]
    by = collections.defaultdict(list)
    for r in meta.iter_rows(named=True):
        if (r["annotations"] or "").strip():
            by[r["camera"]].append(r)
    pos = []
    for c in sorted(by):                     # 카메라마다 20장까지, 같은 시각대는 한 장
        seen, pick = set(), by[c][:]
        rng.shuffle(pick)
        for r in pick:
            if r["date"][:13] not in seen and len(seen) < 20:
                seen.add(r["date"][:13])
                pos.append(r)
    want = {r["i"]: r for r in neg + pos}
    print("오탐 사진", len(neg), "연기 사진", len(pos), flush=True)
    det = Detector(str(ROOT / a.weights), conf=a.conf)
    rows = []
    ids = sorted(want)
    for k in range(0, len(ids), 100):
        part = lf.with_row_index("i").filter(pl.col("i").is_in(ids[k:k + 100])).select("i", "image").collect()
        for x in part.iter_rows(named=True):
            r = want[x["i"]]
            img = Image.open(io.BytesIO(x["image"]["bytes"])).convert("RGB")
            img.save(tmp, quality=95)
            W, H = img.size
            gt = []
            for l in (r["annotations"] or "").strip().splitlines():
                cx, cy, w, h = map(float, l.split()[1:5])
                gt.append(((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H))
            frame, _t = det.run(str(tmp), x["i"])
            for j, d in enumerate(frame["detections"][: a.max_dets]):
                b = d["bbox"]
                c = (b[0] + b[2] / 2, b[1] + b[3] / 2)
                cid = f"p{x['i']:05d}_{j}"
                smoke = any(iou(b, s) >= 0.1 or inside(c, s) for s in gt)
                crop_det(img, b, min_side=max(160, W // 6)).save(crops / f"{cid}.png")
                rows.append({"id": cid, "kind": "오탐사진" if not gt else "연기사진", "place": site(r["camera"]),
                             "score": d["score"], "smoke": smoke})
        print(k + len(part), len(rows), sum(r["smoke"] for r in rows), flush=True)
    tmp.unlink(missing_ok=True)
    write(OUT / "pyro_all.jsonl", rows)
    print(collections.Counter((r["kind"], r["smoke"]) for r in rows))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--weights", default="runs/smoke_1260_960/weights/best.pt")
    p.add_argument("--conf", type=float, default=0.01)
    p.add_argument("--max-dets", type=int, default=2)
    a = ap.parse_args()
    {"prep": cmd_prep}[a.cmd](a)


if __name__ == "__main__":
    main()
