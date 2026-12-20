# -*- coding: utf-8 -*-
"""카메라 각도가 조금 틀릴 때 지도 위 위치가 얼마나 움직이는지 계산한다 (기하 계산, 실측 아님).

드론 위치(GPS)가 정확해도, 카메라가 내려다보는 각도가 1도 틀리면 시선이 땅에 닿는 지점이
앞뒤로 움직인다. 얕게 내려다볼수록 이 움직임이 커진다. 평지를 가정한다.

    python tools/angle_sensitivity.py            # 표 출력 + results/angle_sensitivity.csv, .png

- 앞뒤 이동: 고도 h, 내려다보는 각 θ 에서 땅까지 수평 거리 d = h / tan θ.
  각도가 δ 만큼 얕게 틀리면 d' = h / tan(θ - δ), 이동 = d' - d (멀어지는 쪽이 더 크다)
- 옆 이동: 기수가 δ 틀리면 d · tan δ
- 실측(results/drone_error_1124_all.csv 에서 "보정 없음"을 뺀 29건, 11/24 명지대 비행)은 점으로 같이 그린다
"""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "results/angle_sensitivity.csv"
OUT_PNG = ROOT / "results/angle_sensitivity.png"
REAL = ROOT / "results/drone_error_1124_all.csv"   # 보정 없음 행을 뺀 29건 (docs/radius_tightness.md 와 같은 기준)


def along_shift(h, d, delta_deg):
    """각도가 delta 만큼 얕게 틀렸을 때 앞쪽으로 밀리는 거리(m). 지평선을 넘으면 inf."""
    th = math.atan2(h, d)
    th2 = th - math.radians(delta_deg)
    if th2 <= 0:
        return math.inf
    return h / math.tan(th2) - d


def side_shift(d, delta_deg):
    return d * math.tan(math.radians(delta_deg))


def main():
    rows = []
    for h in (60, 120):
        for d in range(100, 1001, 50):
            dep = math.degrees(math.atan2(h, d))
            rows.append({"alt_m": h, "dist_m": d, "depression_deg": round(dep, 1),
                         "pitch1_far_m": round(along_shift(h, d, 1.0), 1),
                         "pitch1_near_m": round(-along_shift(h, d, -1.0), 1),
                         "heading1_side_m": round(side_shift(d, 1.0), 1)})
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("고도  거리  내려다보는각  각도1도(멀리/가까이)  기수1도(옆)")
    for r in rows:
        if r["dist_m"] in (100, 200, 300, 500, 659, 700, 1000) or r["dist_m"] % 200 == 0:
            print(f"{r['alt_m']:>4} {r['dist_m']:>5} {r['depression_deg']:>9}°"
                  f"  {r['pitch1_far_m']:>7} / {r['pitch1_near_m']:<7} {r['heading1_side_m']:>7}")

    # 시연 장면(659m, 11도)과 접근 후(286m, 24도) 그대로
    for d, dep in ((659, 11), (286, 24)):
        h = d * math.tan(math.radians(dep))
        print(f"시연 장면 거리 {d}m, {dep}도 (고도 차 {h:.0f}m): 각도 1도 → "
              f"멀리 {along_shift(h, d, 1):.0f}m / 가까이 {-along_shift(h, d, -1):.0f}m, 기수 1도 → 옆 {side_shift(d, 1):.0f}m")

    real = []
    if REAL.exists():
        for r in csv.DictReader(open(REAL, encoding="utf-8-sig")):
            if r["height_mode"] == "보정 없음":
                continue
            d, h = float(r["dist_m"]), float(r["alt_above_target_m"])
            real.append((d, float(r["err_m"]), math.degrees(math.atan2(h, d))))
        ds = [x[0] for x in real]
        deps = [x[2] for x in real]
        print(f"실측 {len(real)}건: 거리 {min(ds):.0f}~{max(ds):.0f}m, 내려다보는 각 {min(deps):.0f}~{max(deps):.0f}도")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ("Pretendard", "Malgun Gothic"):
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=200)
    for h, ls in ((120, "-"), (60, "--")):
        xs = [r["dist_m"] for r in rows if r["alt_m"] == h]
        ys = [r["pitch1_far_m"] for r in rows if r["alt_m"] == h]
        ax.plot(xs, ys, ls, color="#2b5d8a", label=f"카메라 각도 1도 (고도 {h}m)")
    xs = [r["dist_m"] for r in rows if r["alt_m"] == 120]
    ax.plot(xs, [r["heading1_side_m"] for r in rows if r["alt_m"] == 120], ":", color="#7a7a7a", label="기수 1도 (옆으로)")
    if real:
        ax.scatter([x[0] for x in real], [x[1] for x in real], s=12, color="#c0504d", zorder=3,
                   label="실측 위치 오차 (11/24 비행)")
    ax.set_xlabel("드론과 연기 사이 거리 (m)")
    ax.set_ylabel("지도 위 위치 이동 (m)")
    ax.set_ylim(0, 250)
    ax.set_xlim(50, 1000)
    ax.grid(alpha=.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_PNG)
    print(f"저장: {OUT_CSV}, {OUT_PNG}")


if __name__ == "__main__":
    main()
