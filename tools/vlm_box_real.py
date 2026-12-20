# -*- coding: utf-8 -*-
"""실제 사진에서 VLM 이 연기 상자를 제대로 그리는지 본다 (WBS 4.7 ① 보충).

시뮬레이터 31장에서는 VLM 에게 영어로 연기 상자를 그리게 하고 그 상자로 탐지 후보를 고르면
크게 틀리던 사진이 줄었다(tools/vlm_point_base.py). 시뮬레이터 연기는 하늘을 배경으로 선
흰 덩어리라 찾기 쉽다. 실제 사진(71330)에는 촬영 좌표가 없어 위치 오차는 못 재지만 연기
라벨은 있으므로, 상자가 라벨과 맞는지와 그 상자로 고른 탐지가 진짜 연기인지를 잰다.

    python tools/vlm_box_real.py
    python tools/vlm_box_real.py --report-only

대상  data/eval_100 (평가셋 100장), data/situation_150 (장소를 섞은 150장)
탐지  검증기 결과를 그대로 읽는다 (runs/verify_real, runs/verify_situation)

묻는 방식
    box       "Locate the smoke plume ... bbox" (시뮬레이터에서 쓴 질문 그대로). 전체 사진
    box_none  연기가 없으면 [] 를 내라고 덧붙인 질문. 연기 아닌 사진에만 묻는다

재는 것 (연기 사진)
    - 상자가 연기 라벨과 겹치는가: IoU, 상자 중심이 라벨 안인가, 연기 면적 구간별
    - 밑동 자리: 라벨 아래 변 가운데까지의 거리(화면 너비 대비). VLM 상자 아래 가운데,
      conf 최고 탐지, VLM 상자에 가장 가까운 탐지를 나란히
    - 좌표에 쓸 탐지가 헛탐지인 사진 수: conf 최고, 검증기(P(예) 0.7 이상 중 conf 최고),
      VLM 상자에 가장 가까운 탐지
재는 것 (연기 아닌 사진)
    - 상자를 그린 사진 수(구름, 굴뚝연기, 안개연무별)
"""
import argparse
import glob
import json
import math
import re
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))

SETS = {"eval100": ("data/eval_100", "runs/verify_real"), "mix150": ("data/situation_150", "runs/verify_situation")}
SMOKE = {1, 2}                # 흑색연기, 백색/회색연기
PROMPTS = {
    "box": "Locate the smoke plume in the image and output its bbox coordinates in JSON format.",
    "box_none": "If there is smoke in the image, locate the smoke plume and output its bbox coordinates "
                "in JSON format. If there is no smoke, output an empty list [].",
}
AREA_BINS = ((0, 0.005, "0.5% 미만"), (0.005, 0.02, "0.5~2%"), (0.02, 0.05, "2~5%"), (0.05, 9, "5% 이상"))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def base(b):                   # xyxy 상자의 아래 변 가운데
    return (b[0] + b[2]) / 2, b[3]


def load():
    rows = []
    for name, (data, dets) in SETS.items():
        imgs = sorted(glob.glob(str(ROOT / data / "images" / "eval" / "*.jpg")))
        dj = [json.loads(l) for l in open(ROOT / dets / "verify_real.jsonl", encoding="utf-8")]
        for i, jpg in enumerate(imgs):
            lab = json.load(open(ROOT / data / "labels" / "eval" / (Path(jpg).stem + ".json"), encoding="utf-8"))
            W, H = lab["images"][0]["width"], lab["images"][0]["height"]
            smoke = [xyxy(a["bbox"]) for a in lab["annotations"] if a["category_id"] in SMOKE]
            area = sum(a["area"] for a in lab["annotations"] if a["category_id"] in SMOKE) / (W * H)
            stem = Path(jpg).stem
            try:                       # 평가셋 100장은 파일 이름이 cp437 로 깨져 있다
                stem = stem.encode("cp437").decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                pass
            parts = stem.split("_")
            rows.append({"set": name, "i": i, "jpg": jpg, "W": W, "H": H, "smoke": smoke, "area": area,
                         "positive": parts[0].startswith("Positive"), "cls": parts[1],
                         "dets": [{"box": xyxy(d["bbox"]), "score": d["score"], "p_yes": d["p_yes"],
                                   "smoke": d["smoke"]} for d in dj[i]["dets"]]})
    return rows


def parse_boxes(raw):
    out = []
    for m in re.finditer(r'"bbox(?:_2d)?"\s*:\s*\[([^\]]+)\]', raw):
        try:
            v = [float(x) for x in m.group(1).split(",")[:4]]
        except ValueError:
            continue
        if len(v) == 4:
            out.append([min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3])])
    return out


def run(a, rows, out):
    from PIL import Image
    from vlm_point_base import Pointer
    done = set()
    if out.is_file():
        done = {(r["prompt"], r["set"], r["i"]) for r in map(json.loads, open(out, encoding="utf-8"))}
    pt = Pointer()
    with open(out, "a", encoding="utf-8") as fo:
        for name in a.prompts:
            for k, r in enumerate(rows):
                if (name, r["set"], r["i"]) in done or (name == "box_none" and r["positive"]):
                    continue
                img = Image.open(r["jpg"]).convert("RGB")
                img.thumbnail((1024, 1024))                 # vlm_client.py 와 같음
                t0 = time.perf_counter()
                raw, (mw, mh) = pt.ask(img, PROMPTS[name], max_new_tokens=a.max_new_tokens)
                boxes = [[b[0] * r["W"] / mw, b[1] * r["H"] / mh, b[2] * r["W"] / mw, b[3] * r["H"] / mh]
                         for b in parse_boxes(raw)]
                fo.write(json.dumps({"prompt": name, "set": r["set"], "i": r["i"], "raw": raw[:300],
                                     "boxes": [[round(v, 1) for v in b] for b in boxes],
                                     "ms": round((time.perf_counter() - t0) * 1000)}, ensure_ascii=False) + "\n")
                fo.flush()
                if k % 25 == 0:
                    print(name, k, "/", len(rows), flush=True)


def report(rows, out, tau):
    recs = {(r["prompt"], r["set"], r["i"]): r for r in map(json.loads, open(out, encoding="utf-8"))}
    for s in SETS:
        rs = [r for r in rows if r["set"] == s and ("box", s, r["i"]) in recs]
        if not rs:
            continue
        pos = [r for r in rs if r["positive"] and r["smoke"]]
        neg = [r for r in rs if not r["positive"]]
        print(f"\n===== {s}: 연기 사진 {len(pos)}장, 연기 아닌 사진 {len(neg)}장 =====")
        got = lambda r: recs[("box", s, r["i"])]["boxes"]
        print(f"연기 사진에서 상자를 낸 사진 {sum(bool(got(r)) for r in pos)}/{len(pos)}, "
              f"한 번 {st.median(recs[('box', s, r['i'])]['ms'] for r in rs):.0f}ms")

        def hit(r):
            best = 0.0
            inside = False
            for b in got(r):
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                for g in r["smoke"]:
                    best = max(best, iou(b, g))
                    inside = inside or (g[0] <= cx <= g[2] and g[1] <= cy <= g[3])
            return best, inside
        print(f"{'연기 면적':10}{'장수':>5}{'IoU 0.3 이상':>12}{'IoU 0.1 이상':>12}{'중심이 라벨 안':>13}{'IoU 중앙값':>10}")
        for lo, hi, nm in AREA_BINS + ((0, 9, "전체"),):
            g = [r for r in pos if lo <= r["area"] < hi]
            if not g:
                continue
            h = [hit(r) for r in g]
            print(f"{nm:10}{len(g):>5}{sum(v[0] >= 0.3 for v in h):>10}{sum(v[0] >= 0.1 for v in h):>12}"
                  f"{sum(v[1] for v in h):>12}{st.median(v[0] for v in h):>12.2f}")

        # 밑동 자리: 라벨 아래 변 가운데까지 거리(화면 너비 대비)
        def dist(r, p):
            return min(math.hypot(p[0] - base(g)[0], p[1] - base(g)[1]) for g in r["smoke"]) / r["W"]

        def nearest(r):
            if not got(r) or not r["dets"]:
                return None
            vb = max(got(r), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            p = base(vb)
            return min(r["dets"], key=lambda d: math.hypot(base(d["box"])[0] - p[0], base(d["box"])[1] - p[1]))

        def verified(r):
            ok = [d for d in r["dets"] if d["p_yes"] >= tau]
            return max(ok or r["dets"], key=lambda d: d["score"])
        both = [r for r in pos if r["dets"] and got(r)]
        print(f"\n밑동 자리 (탐지와 VLM 상자가 모두 있는 연기 사진 {len(both)}장, 거리는 화면 너비 대비)")
        cols = {"conf 최고 탐지": lambda r: base(max(r["dets"], key=lambda d: d["score"])["box"]),
                "검증기로 고른 탐지": lambda r: base(verified(r)["box"]),
                "VLM 상자 아래 가운데": lambda r: base(max(got(r), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))),
                "VLM 상자에 가까운 탐지": lambda r: base(nearest(r)["box"])}
        for nm, f in cols.items():
            d = [dist(r, f(r)) for r in both]
            print(f"  {nm:16} 중앙값 {st.median(d):.3f}  평균 {st.mean(d):.3f}  5% 안 {sum(v <= 0.05 for v in d)}/{len(d)}  "
                  f"20% 넘음 {sum(v > 0.2 for v in d)}")

        # 좌표에 쓸 탐지가 헛탐지인 사진
        det_pos = [r for r in pos if r["dets"]]
        print(f"\n좌표에 쓸 탐지가 헛탐지인 사진 (탐지가 있는 연기 사진 {len(det_pos)}장)")
        print(f"  conf 최고           {sum(not max(r['dets'], key=lambda d: d['score'])['smoke'] for r in det_pos)}")
        print(f"  검증기              {sum(not verified(r)['smoke'] for r in det_pos)}")
        nn = [(r, nearest(r)) for r in det_pos]
        print(f"  VLM 상자에 가까운 탐지 {sum(not (d or max(r['dets'], key=lambda x: x['score']))['smoke'] for r, d in nn)}"
              f"  (상자가 없어 conf 최고로 대신한 사진 {sum(d is None for _, d in nn)})")
        both_rule = 0
        for r, d in nn:
            ok = [x for x in r["dets"] if x["p_yes"] >= tau] or r["dets"]
            if got(r):
                p = base(max(got(r), key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))
                pick = min(ok, key=lambda x: math.hypot(base(x["box"])[0] - p[0], base(x["box"])[1] - p[1]))
            else:
                pick = max(ok, key=lambda x: x["score"])
            both_rule += not pick["smoke"]
        print(f"  검증기 통과 중 VLM 상자에 가까운 탐지 {both_rule}")

        print("\n연기 아닌 사진에서 상자를 그린 수")
        for c in sorted({r["cls"] for r in neg}):
            g = [r for r in neg if r["cls"] == c]
            n2 = [r for r in g if ("box_none", s, r["i"]) in recs]
            print(f"  {c:8} 질문 box {sum(bool(got(r)) for r in g)}/{len(g)}"
                  + (f"   질문 box_none {sum(bool(recs[('box_none', s, r['i'])]['boxes']) for r in n2)}/{len(n2)}" if n2 else ""))


def main():
    ap = argparse.ArgumentParser(description="실제 사진에서 VLM 연기 상자 확인 (4.7 ① 보충)")
    ap.add_argument("--out", default="runs/box_real/boxes.jsonl")
    ap.add_argument("--prompts", nargs="+", default=["box", "box_none"])
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    rows = load()
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    print("사진", len(rows), "장", {s: sum(r["set"] == s for r in rows) for s in SETS}, flush=True)
    if not a.report_only:
        run(a, rows, out)
    report(rows, out, a.tau)


if __name__ == "__main__":
    main()
