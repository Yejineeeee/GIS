# -*- coding: utf-8 -*-
"""연기 사진에서 '연기 아님'으로 들어간 조각 안에 연기 라벨이 얼마나 들어 있는지 좌표로 센다(사진은 보지 않는다).

    python tools/lora_verifier_labelcheck.py

조각은 탐지 박스보다 넓다(사방 25%, 최소 사진 너비의 1/6). 정답은 탐지 박스와 라벨 상자로 정해서,
조각에는 연기가 보이는데 정답은 '연기 아님'인 경우가 생길 수 있다.
라벨이 없는 옅은 연기는 이 방법으로 셀 수 없다.
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))
from hardneg_probe import nfc, place, test_keys, video  # noqa: E402
from lora_verifier import OLD, OUT, read, write  # noqa: E402

OUTF = OUT / "labelcheck.jsonl"


def stat(W, H, polys, b):
    """연기 다각형(픽셀)과 조각 창의 관계."""
    s = 4                                            # 1/4 로 줄인 마스크
    m = Image.new("L", (W // s + 1, H // s + 1))
    dr = ImageDraw.Draw(m)
    for p in polys:
        dr.polygon([(x / s, y / s) for x, y in p], fill=1)
    m = np.asarray(m)
    side = max(max(b[2], b[3]) * 1.5, max(160, W // 6))
    cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2

    def win(x0, y0, x1, y1):
        x0, y0, x1, y1 = (int(max(v, 0) / s) for v in (x0, y0, x1, y1))
        return m[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    c = win(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    d = win(b[0], b[1], b[0] + b[2], b[1] + b[3])
    return {"crop_frac": round(float(c.mean()), 4), "box_frac": round(float(d.mean()), 4),
            "crop_of_label": round(float(c.sum() / max(m.sum(), 1)), 4)}


def polys_txt(f, W, H):
    out = []
    for line in open(f, encoding="utf-8"):
        v = list(map(float, line.split()[1:]))
        if len(v) >= 6:
            out.append([(x * W, y * H) for x, y in zip(v[::2], v[1::2])])
    return out


def train_rows():
    from detect import Detector
    tr = {r["id"]: r for r in map(json.loads, open(OLD / "train.jsonl", encoding="utf-8"))}
    used = {r["id"]: "A" for r in read(OUT / "train_A.jsonl") if r["src"] == "aihub"}
    used.update({r["id"]: "val" for r in read(OUT / "val_aihub.jsonl")})
    sp, sv = test_keys()
    det, n, bad = Detector(str(ROOT / "runs/smoke_1260_960/weights/best.pt"), conf=0.05), 0, 0
    for split in ("train", "val"):
        for jpg in sorted(glob.glob(str(ROOT / "data/yolo_1260/images" / split / "*.jpg"))):
            name = nfc(Path(jpg).name)
            if place(name) in sp or video(name) in sv:
                continue
            n += 1
            if not name.startswith("Positive"):
                continue
            ids = [f"{n:04d}_{j}" for j in range(5) if f"{n:04d}_{j}" in tr]
            if not ids:
                continue
            fr, _ = det.run(jpg, n)
            W, H = Image.open(jpg).size
            ps = polys_txt(ROOT / "data/yolo_1260/labels" / split / (Path(jpg).stem + ".txt"), W, H)
            for j, d in enumerate(fr["detections"][:5]):
                r = tr.get(f"{n:04d}_{j}")
                if r is None or r["image"] != name or abs(r["score"] - d["score"]) > 0.02:
                    bad += 1
                    continue
                yield {"set": used.get(r["id"], "안씀"), "id": r["id"], "image": name, "smoke": r["smoke"],
                       **stat(W, H, ps, d["bbox"])}
            if n % 200 == 0:
                print(n, "어긋남", bad, flush=True)
    print("어긋남", bad)


def eval_rows(nm, f, d):
    for r in read(ROOT / f):
        if not r["positive"]:
            continue
        jpg = next(p for p in (ROOT / d / "images/eval").glob("*.jpg") if nfc(p.name) == nfc(r["image"]))
        lab = json.load(open(ROOT / d / "labels/eval" / (jpg.stem + ".json"), encoding="utf-8"))
        W, H = Image.open(jpg).size
        lw = lab["images"][0]["width"]
        assert lw == W, (lw, W)
        ps = [list(zip(q[::2], q[1::2])) for an in lab["annotations"] if an["category_id"] in (1, 2, 3)
              for q in an["segmentation"] if len(q) >= 6]
        for x in r["dets"]:
            yield {"set": nm, "id": f"{r['i']:03d}_{x['j']}", "image": nfc(r["image"]), "smoke": x["smoke"],
                   **stat(W, H, ps, x["bbox"])}


def main():
    rows = list(eval_rows("eval", "runs/verify_real_v2/verify_real.jsonl", sys.argv[1] if len(sys.argv) > 1 else "data/eval_100_v2"))
    rows += eval_rows("mix150", "runs/verify_situation/verify_real.jsonl", "data/situation_150")
    rows += train_rows()
    write(OUTF, rows)
    for nm in ("A", "val", "eval", "mix150"):
        for sm in (False, True):
            rs = [r for r in rows if r["set"] == nm and r["smoke"] == sm]
            if not rs:
                continue
            cnt = {t: sum(r["crop_frac"] > t for r in rs) for t in (0, 0.01, 0.05, 0.1)}
            print(nm, "연기" if sm else "연기 아님", len(rs), "조각에 연기 라벨이 차지하는 비율 >", cnt,
                  "| 탐지 박스에 겹침 >0", sum(r["box_frac"] > 0 for r in rs),
                  "| 라벨 절반 이상이 조각 안", sum(r["crop_of_label"] >= 0.5 for r in rs))
    print(collections.Counter(r["set"] for r in rows))


if __name__ == "__main__":
    main()
