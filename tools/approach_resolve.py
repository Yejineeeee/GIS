# -*- coding: utf-8 -*-
"""미확정으로 보류한 발화점에 드론이 다가가면 얼마나 판정이 나오는지 잰다.

    python tools/approach_resolve.py 0 1 2   # 시드별로 재기
    python tools/approach_resolve.py         # 집계

정해 둔 것 (재기 전에 고정)
- 발화점, 방향은 runs/verdict_compare/verdict_compare.jsonl 의 600곳 그대로. 자세 잡음과 탐지 오차 방식도 같다
- 처음 거리에서 확정되지 않은 곳에, 같은 방향으로 300m, 200m 까지 다가갔다고 보고 다시 판정한다
- 시드 3개로 되풀이한다. 다가가지 못하는 상황(배터리, 비행 금지 구역)은 다루지 않는다
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "geo"))
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))
from chimney_zone import load  # noqa: E402
from dem import Dem  # noqa: E402
from query import query, to_5179  # noqa: E402
from transform import move, to_position  # noqa: E402
from verdict import judge  # noqa: E402
from verdict_compare import ALT, FIRE_BASE_M, NOISE, dep_of, frame_offsets, score  # noqa: E402


def main():
    recs = [json.loads(l) for l in open(ROOT / "runs/verdict_compare/verdict_compare.jsonl", encoding="utf-8")]
    geo = load(ROOT / "data/zoning_gn")
    dem = Dem([str(ROOT / "data/geo_moraegogae/37808.img"), str(ROOT / "data/geo_moraegogae/37804.img")])
    frames = frame_offsets()

    def run(r, D, rng):
        flat, flon = r["fire"]
        bearing = r["bearing"]
        fr = rng.choice([f for f in frames if f["D"] == D])
        dlat, dlon = move(flat, flon, D * math.sin(math.radians(bearing)), D * math.cos(math.radians(bearing)))
        fg, dg = dem.height(*to_5179(flon, flat)), dem.height(*to_5179(dlon, dlat))
        if fg is None or dg is None:
            return None
        dep = dep_of(ALT + dg - (fg + FIRE_BASE_M), D)
        pitch = fr["aim"] - dep
        W, H = fr["W"], fr["H"]
        f = (W / 2) / math.tan(math.radians(fr["hfov"]) / 2)
        px = W / 2 + fr["V2"][0]
        py = H / 2 + f * math.tan(math.radians(dep + pitch)) + fr["V2"][1]
        nla, nlo = move(dlat, dlon, rng.gauss(0, NOISE["h"]), rng.gauss(0, NOISE["h"]))
        cam = {"lat": nla, "lon": nlo, "alt_m": ALT + rng.gauss(0, NOISE["alt"]), "alt_ref": "지면",
               "heading_deg": (bearing + 180 + rng.gauss(0, NOISE["heading"])) % 360,
               "pitch_deg": pitch + rng.gauss(0, NOISE["pitch"]), "hfov_deg": fr["hfov"], "source": "가상"}
        try:
            pos, info = to_position({"image_size": {"width": W, "height": H}, "camera": cam},
                                    {"polygon": None, "bbox": [px - .5, py - 1, 1, 1]}, dem=dem)
        except ValueError:
            return None
        lu, _, qi = query(geo, pos["lat"], pos["lon"], pos["error_radius_m"], n_points=600)
        k, _ = judge(lu, pos["error_radius_m"], qi["landuse_coverage"], info["shallow"])
        return score(k, lu, r["truth"])

    out = ROOT / "runs" / "approach_resolve"
    out.mkdir(parents=True, exist_ok=True)
    for seed in [int(x) for x in sys.argv[1:]]:        # 시드마다 따로 저장한다. 인자가 없으면 저장된 것으로 집계만 한다
        all_rows = []
        rng = random.Random(seed)
        for i, r in enumerate(recs):
            row = {"i": i, "seed": seed, "D": r["D"], "first": run(r, r["D"], rng)}
            for D in (300, 200):
                row[str(D)] = run(r, D, rng) if D < r["D"] else None
            all_rows.append(row)
        json.dump(all_rows, open(out / f"rows_{seed}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print("시드", seed, flush=True)
    if sys.argv[1:]:
        return
    all_rows = [r for s in range(3) for r in json.load(open(out / f"rows_{s}.json", encoding="utf-8"))]
    fin = ("맞는 확정", "틀린 단정")
    for seed in (0, 1, 2, None):
        rs = [r for r in all_rows if (seed is None or r["seed"] == seed) and r["first"]]
        print("==", "시드", seed, "사례", len(rs), "처음 확정", f"{sum(r['first'] in fin for r in rs) / len(rs):.1%}",
              "틀린 단정", f"{sum(r['first'] == '틀린 단정' for r in rs) / len(rs):.1%}")
        for D in ("300", "200"):
            q = [r for r in rs if r["first"] not in fin and r[D]]
            c = Counter(r[D] for r in q)
            print("  보류", len(q), f"-> {D}m:", {k: f"{v / max(len(q), 1):.1%}" for k, v in c.most_common()})
    # 처음 보류한 곳을 200m 까지 다가가 확정하고, 나머지는 처음 판정을 유지했을 때 전체
    rs = [r for r in all_rows if r["first"]]
    last = [r["200"] if (r["first"] not in fin and r["200"]) else r["first"] for r in rs]
    print("다가간 뒤 전체: 확정", f"{sum(v in fin for v in last) / len(rs):.1%}", "틀린 단정", f"{sum(v == '틀린 단정' for v in last) / len(rs):.1%}",
          "확정 정확도", f"{sum(v == '맞는 확정' for v in last) / max(sum(v in fin for v in last), 1):.1%}")


if __name__ == "__main__":
    main()
