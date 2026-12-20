# -*- coding: utf-8 -*-
"""다가갔을 때 한 점 조회와 오차 반경 판정을 같은 조건으로 비교한다.

    python tools/approach_onepoint.py 0 1 2   # 시드별로 재기

정해 둔 것 (재기 전에 고정)
- 발화점, 방향, 잡음, 시드는 tools/approach_resolve.py 와 같다(난수 순서도 같아 같은 추정 위치가 나온다)
- 한 점 조회는 계산한 위치 한 점의 용도를 그대로 답한다. 처음, 300m, 200m 모두 낸다
- 장마다 오차 반경도 남겨, 같은 수만 확정하게 맞춘 비교(반경이 작은 것부터)를 할 수 있게 한다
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
        one, _, _ = query(geo, pos["lat"], pos["lon"], 1, n_points=60)
        return [score(k, lu, r["truth"]), bool(one) and one[0]["name"] == r["truth"], pos["error_radius_m"]]

    out = ROOT / "runs" / "approach_onepoint"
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


if __name__ == "__main__":
    main()
