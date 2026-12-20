# -*- coding: utf-8 -*-
"""처음 보는 장소의 연기에서도 2단계가 괜찮은지, 학습 장소를 묶음으로 빼 가며 잰다.

    python tools/clip_cascade_places.py

정해 둔 것 (재기 전에 고정)
- 조각 2,025개(장소 25곳)를 장소 단위 5겹으로 나눠, 그 장소를 뺀 나머지로 CLIP 탐침(C=0.01)을 학습해 점수를 낸다.
  VLM 은 학습이 없으니 P(예) 그대로(문턱 0.7). 2단계 구간은 0.2~0.8
- 시스템에 넣는 기준: 연기 남김이 VLM 보다 5개 넘게 줄지 않고(연기 1,000개 기준), 헛탐지 거름이 VLM 이상,
  연기 탐지 조각의 사진을 놓치는 장소가 VLM 보다 늘지 않을 것
- 평가셋 조건은 이미 확인함(127/131, 42/46)
"""
import collections
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
from clip_cascade import OLD, cascade, rd  # noqa: E402
from clip_probe import D  # noqa: E402
from hardneg_probe import Logit  # noqa: E402

R = rd(OLD / "train.jsonl")
y = np.array([r["smoke"] for r in R])
pl = np.array([r["place"] for r in R])
F = np.load(D / "feat_clip.npz")["train"]
P = np.load(OLD / "feat_train.npz")
assert list(P["ids"]) == [r["id"] for r in R]
v = P["p"]
us = sorted(set(pl))
fold = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(us))}
fd = np.array([fold[p] for p in pl])
c = np.zeros(len(R))
for k in range(5):
    t = fd == k
    c[t] = Logit(.01).fit(F[~t], y[~t].astype(int)).proba(F[t])
kind = np.array([r["kind"] if r["kind"] in ("구름", "굴뚝연기", "안개연무") else "다른 곳" for r in R])
q, use = cascade(c, v, .2, .8)
A = {"VLM": v >= .7, "CLIP 0.5": c >= .5, "2단계": q >= .5}
for nm, a in A.items():
    print(nm, "연기", int((a & y).sum()), "/", int(y.sum()), "헛탐지 거름", int((~a & ~y).sum()), "/", int((~y).sum()),
          {k: f"{int((~a & ~y & (kind == k)).sum())}/{int((~y & (kind == k)).sum())}" for k in sorted(set(kind))})
print("VLM 호출", f"{use.mean():.0%}", "| 겹별 연기", [int((y & (fd == k)).sum()) for k in range(5)])
print("연기 남김 장소별 (VLM, CLIP, 2단계 / 전체)")
for p in us:
    i = y & (pl == p)
    if i.sum():
        print("  ", p, [int((A[n] & i).sum()) for n in A], int(i.sum()), "호출", f"{use[i].mean():.0%}")
# 참고: 연기를 같은 수 남길 때 (이 자료에서 문턱을 정한 값)
k = int((A["VLM"] & y).sum())
t = np.sort(c[y])[::-1][k - 1]
print("CLIP 을 연기", k, "개 남기게 하면 헛탐지 거름", int(((c < t) & ~y).sum()), "/", int((~y).sum()), "문턱", round(float(t), 3), "| VLM", int((~A["VLM"] & ~y).sum()))
auc = lambda s: float((s[y][:, None] > s[~y]).mean() + .5 * (s[y][:, None] == s[~y]).mean())
print("AUC VLM", round(auc(v), 3), "CLIP", round(auc(c), 3))
for ex in ("강원도강릉시솔향수목원",):
    m = pl != ex
    print(ex, "뺀 나머지: AUC VLM", round(float((v[y & m][:, None] > v[~y & m]).mean()), 3), "CLIP", round(float((c[y & m][:, None] > c[~y & m]).mean()), 3),
          {n: (int((a & y & m).sum()), int((~a & ~y & m).sum())) for n, a in A.items()}, "/", int((y & m).sum()), int((~y & m).sum()))
m = pl != "강원도강릉시솔향수목원"
kk = int((A["VLM"] & y & m).sum())
tt = np.sort(c[y & m])[::-1][kk - 1]
print("솔향수목원 뺀 나머지, CLIP 이 연기", kk, "개 남기게 하면 헛탐지 거름", int(((c < tt) & ~y & m).sum()), "/", int((~y & m).sum()), "| VLM", int((~A["VLM"] & ~y & m).sum()))
