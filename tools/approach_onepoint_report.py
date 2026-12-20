# -*- coding: utf-8 -*-
"""tools/approach_onepoint.py 결과를 집계한다. 한 점과 반경 판정을 같은 관측에서 비교한다."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "runs/approach_onepoint"
R = [r for f in sorted(P.glob("rows_*.json")) for r in json.load(open(f, encoding="utf-8"))]
fin = ("맞는 확정", "틀린 단정")
R = [r for r in R if r["first"]]
print("사례", len(R))
for far in (300, 200):
    rows = []
    for how in ("처음", "모두 접근", "보류만 접근"):
        v = []
        for r in R:
            f, n = r["first"], r[str(far)]
            v.append(n if n and (how == "모두 접근" or (how == "보류만 접근" and f[0] not in fin)) else f)
        one = sum(not x[1] for x in v) / len(v)
        conf = [x for x in v if x[0] in fin]
        bad = sum(x[0] == "틀린 단정" for x in conf)
        top = sorted(v, key=lambda x: x[2])[:len(conf)]
        print(far, how, f"| 한 점: 전부 답함, 틀림 {one:.1%} | 반경: 확정 {len(conf) / len(v):.1%} 틀림 {bad / len(v):.1%} 확정 정확도 {1 - bad / len(conf):.1%}"
              f" | 같은 수 한 점 정확도 {sum(x[1] for x in top) / len(top):.1%}"
              f" | 확정한 그 곳의 한 점 정확도 {sum(x[1] for x in conf) / len(conf):.1%}"
              f" | 확정하지 않은 곳의 한 점 정확도 {sum(x[1] for x in v if x[0] not in fin) / max(1, len(v) - len(conf)):.1%}")
