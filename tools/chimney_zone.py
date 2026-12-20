# -*- coding: utf-8 -*-
"""오차 반경 안에 공업지역이 많으면 '굴뚝 가능성'을 붙이는 규칙을 모의로 잰다. 알람은 지우지 않는다.

    python tools/chimney_zone.py data/zoning_gn

7주차(docs/buildings.md)는 건물 유무로 봤다. 여기서는 용도지역의 준공업, 일반공업지역으로 본다.
정해 둔 것 (재기 전에 고정)
- 규칙: 반경 안 공업지역 비율 0.5 이상이면 표시. 참고로 '한 점이 공업지역', '조금이라도 있음'도 잰다
- 굴뚝: 공업지역 폴리곤 안 무작위 지점, 굴뚝 높이 10~40m (연기가 굴뚝 끝에서 시작해 위치가 밀린다)
- 산불: 녹지, 관리, 농림지역 안 무작위 지점 / 공업지역 300m 안의 같은 용도 지점. 연기는 지면 2m
- 드론 고도 120m, 자세 잡음은 verdict_compare 와 같고 탐지 오차는 시뮬레이터 프레임의 것을 옮긴다. 땅은 평평하다고 본다
- 성공: 굴뚝 표시 70% 이상, 일반 산불 표시 2% 이하, 공업지역 근처 산불 표시 20% 이하
- 한계: 굴뚝이 실제로 공업지역에 있는지는 이 실험으로 알 수 없다
"""
import glob
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "geo"))
sys.path.insert(0, str(ROOT / "tools"))
from query import GeoData, _bbox, _dist_to_poly, _polys, query, to_5179  # noqa: E402
from transform import move, to_position  # noqa: E402
from verdict_compare import ALT, NOISE, dep_of, frame_offsets, meters  # noqa: E402

N = 300


def load(d):
    """4326 용도지역을 5179 로 바꿔 GeoData 처럼 쓴다."""
    g = GeoData.__new__(GeoData)
    g.landuse, g.buildings, g.dem = [], [], None
    for f in sorted(glob.glob(str(Path(d) / "LT_C_UQ11*.geojson"))):
        for x in json.load(open(f, encoding="utf-8"))["features"]:
            for rings in _polys(x["geometry"]):
                r = [[to_5179(p[0], p[1]) for p in ring] for ring in rings]
                g.landuse.append((x["properties"]["uname"], r, _bbox(r)))
    return g


def main():
    src = sys.argv[1]
    out = ROOT / "runs" / "chimney_zone"
    out.mkdir(parents=True, exist_ok=True)
    geo, frames, rng = load(src), frame_offsets(), random.Random(0)
    ind = [(r, b) for n, r, b in geo.landuse if "공업" in n]
    green = [(n, r, b) for n, r, b in geo.landuse if any(k in n for k in ("녹지", "관리", "농림"))]
    print("용도 폴리곤", len(geo.landuse), "공업", len(ind), "녹지류", len(green))
    import pyproj
    inv = pyproj.Transformer.from_crs(5179, 4326, always_xy=True)
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])

    def pick(polys):
        while True:
            r, b = rng.choices(polys, weights=[area(p[1]) for p in polys])[0]
            x, y = rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3])
            n = geo.landuse_at(x, y)
            if n:
                return x, y, n
    gp = [(r, b) for _, r, b in green]
    near_box = [(b[0] - 300, b[1] - 300, b[2] + 300, b[3] + 300) for _, b in ind]

    def fire_any():
        while True:
            x, y, n = pick(gp)
            if any(k in n for k in ("녹지", "관리", "농림")):
                return x, y

    def fire_near():
        while True:
            b = rng.choice(near_box)
            x, y = rng.uniform(b[0], b[2]), rng.uniform(b[1], b[3])
            n = geo.landuse_at(x, y)
            if n and any(k in n for k in ("녹지", "관리", "농림")) and \
                    min(_dist_to_poly(x, y, r) for r, _ in ind) <= 300:
                return x, y

    def chimney():
        while True:
            x, y, n = pick(ind)
            if "공업" in n:
                return x, y
    rows = []
    for kind, f in (("굴뚝", chimney), ("산불", fire_any), ("산불(공업 근처)", fire_near)):
        n = 0
        while n < N:
            x, y = f()
            lon, lat = inv.transform(x, y)
            fr = rng.choice(frames)
            D, h = fr["D"], rng.uniform(10, 40) if kind == "굴뚝" else 2.0
            bear = rng.uniform(0, 360)
            dla, dlo = move(lat, lon, D * math.sin(math.radians(bear)), D * math.cos(math.radians(bear)))
            dep = dep_of(ALT - h, D)
            pitch = fr["aim"] - dep
            W, H = fr["W"], fr["H"]
            fpx = (W / 2) / math.tan(math.radians(fr["hfov"]) / 2)
            px, py = W / 2 + fr["V2"][0], H / 2 + fpx * math.tan(math.radians(dep + pitch)) + fr["V2"][1]
            nla, nlo = move(dla, dlo, rng.gauss(0, NOISE["h"]), rng.gauss(0, NOISE["h"]))
            cam = {"lat": nla, "lon": nlo, "alt_m": ALT + rng.gauss(0, NOISE["alt"]), "alt_ref": "지면",
                   "heading_deg": (bear + 180 + rng.gauss(0, NOISE["heading"])) % 360,
                   "pitch_deg": pitch + rng.gauss(0, NOISE["pitch"]), "hfov_deg": fr["hfov"], "source": "가상"}
            try:
                pos, _ = to_position({"image_size": {"width": W, "height": H}, "camera": cam},
                                     {"polygon": None, "bbox": [px - .5, py - 1, 1, 1]})
            except ValueError:
                continue
            lu, _, _ = query(geo, pos["lat"], pos["lon"], pos["error_radius_m"], n_points=600)
            ex, ey = to_5179(pos["lon"], pos["lat"])
            rows.append({"kind": kind, "D": D, "h": round(h, 1), "radius": pos["error_radius_m"],
                         "err": round(meters(pos["lat"], pos["lon"], lat, lon), 1),
                         "ind": round(sum(u["ratio"] for u in lu if "공업" in u["name"]), 3),
                         "one": "공업" in (geo.landuse_at(ex, ey) or "")})
            n += 1
    with open(out / "rows.jsonl", "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    for kind in ("굴뚝", "산불", "산불(공업 근처)"):
        rs = [r for r in rows if r["kind"] == kind]
        pct = lambda f, q=rs: f"{sum(map(f, q)) / max(len(q), 1):.1%}"
        print(kind, len(rs), "| 비율 0.5 이상", pct(lambda r: r["ind"] >= .5), "| 한 점", pct(lambda r: r["one"]),
              "| 조금이라도", pct(lambda r: r["ind"] > 0), "| 반경 중앙", sorted(r["radius"] for r in rs)[len(rs) // 2],
              "| 오차 중앙", sorted(r["err"] for r in rs)[len(rs) // 2], "| 포함률", pct(lambda r: r["err"] <= r["radius"]))
        for lo, hi in ((0, 350), (350, 550), (550, 9999)):
            q = [r for r in rs if lo <= r["D"] < hi]
            print("   거리", lo, hi, len(q), pct(lambda r: r["ind"] >= .5, q))


if __name__ == "__main__":
    main()
