# -*- coding: utf-8 -*-
"""크롭 CNN이 먼저 보고 애매한 것만 VLM이 보는 2단 구성을 잰다.

CLIP 2단계(tools/clip_cascade.py, clip_cascade_places.py)와 같은 틀이다. 앞단만 CLIP 선형 탐침(0.25초)에서
크롭 CNN(tools/crop_cnn.py, CPU 0.014초)으로 바꿨다. VLM 점수는 저장된 값(P(예))을 그대로 쓴다.

    python tools/cnn_cascade.py --out runs/cnn_cascade

정해 둔 것 (재기 전에 고정)
- 앞단 CNN: crop_cnn.py 와 같은 설정(입력 224, 15에폭, 학습 장소 20% 로 에폭 선택). 시드 0, 1, 2 점수의 평균을 CNN 점수로 쓴다
- 주 설정은 coco 초기화. smoke 초기화(우리 탐지기)는 학습 사진 장소를 이미 봤으므로 장소 5겹에서는 새 장소 시험이 안 된다.
  그래서 smoke 는 평가셋과 150장에서만 참고로 낸다
- 2단 구성 두 가지
  A 양쪽: CNN >= hi 면 연기, CNN < lo 면 헛탐지, 그 사이만 VLM(P(예) >= 0.7). 주 구간 0.2~0.8, 참고 0.1~0.9, 0.3~0.7
  B 한쪽: CNN >= hi 면 연기로 보고 VLM 을 건너뛴다. 나머지는 모두 VLM. 주 hi 0.8, 참고 0.9.
    VLM 을 거치지 않고 버려지는 조각이 없다
- 시스템에 넣는 기준 (CLIP 때와 같다. 장소 5겹, 연기 1,000개 기준)
  1) 연기 남김이 VLM 단독보다 5개 넘게 줄지 않는다
  2) 헛탐지 거름이 VLM 단독 이상이다
  3) 연기 조각을 하나도 남기지 못한 장소가 VLM 단독보다 늘지 않는다
- 평가셋(이미 여러 번 쓴 세트)과 150장 결과는 보고만 하고, 설정을 고르는 데 쓰지 않는다
- 시간은 CNN 0.014초 + VLM 을 부른 비율 x 11.9초(CPU GGUF 검증 1회)로 어림한다. 파이프라인 실측이 아니다
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import hardneg_probe as H  # noqa: E402
from crop_cnn import load, predict, train_one  # noqa: E402

T_CNN, T_VLM = 0.014, 11.9
CFG = [("A", .2, .8, True), ("A", .1, .9, False), ("A", .3, .7, False), ("B", None, .8, True), ("B", None, .9, False)]


def cascade(kind, lo, hi, c, v):
    vok = v >= .7
    if kind == "A":
        use = (c >= lo) & (c < hi)
        keep = np.where(use, vok, c >= hi)
    else:
        use = c < hi
        keep = np.where(use, vok, True)
    return keep.astype(bool), use


def counts(keep, y, kind):
    r = {"연기 남김": f"{int((keep & y).sum())}/{int(y.sum())}",
         "헛탐지 거름": f"{int((~keep & ~y).sum())}/{int((~y).sum())}"}
    for k in sorted(set(kind[~y])):
        m = ~y & (kind == k)
        r[k] = f"{int((~keep & m).sum())}/{int(m.sum())}"
    return r


def val_split(places_of, seed=0):
    ps = sorted(set(places_of))
    va = set(np.random.default_rng(seed).permutation(ps)[: max(1, len(ps) // 5)])
    return np.array([p in va for p in places_of])


def cnn_scores(init, Xtr, ytr, ptr, Xte_list, dev, seeds, log):
    """시드마다 학습해 시험 묶음들의 점수를 내고 평균한다."""
    va = val_split(ptr)
    outs = [[] for _ in Xte_list]
    for s in seeds:
        net, a, ep = train_one(init, s, Xtr[~va], ytr[~va], Xtr[va], ytr[va], dev, 15, 224)
        log(f"  {init} seed={s} 검증 AUC {a:.3f} 에폭 {ep}")
        for i, X in enumerate(Xte_list):
            outs[i].append(predict(net, X, dev))
        del net
        torch.cuda.empty_cache()
    return [np.mean(o, 0) for o in outs], [np.array(o) for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/cnn_cascade")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hn = ROOT / "runs" / "hardneg"
    R = [json.loads(l) for l in open(hn / "train.jsonl", encoding="utf-8")]
    y = np.array([r["smoke"] for r in R], bool)
    pl = np.array([r["place"] for r in R])
    kind = np.array([r["kind"] if r["kind"] in ("구름", "굴뚝연기", "안개연무") else "다른 곳" for r in R])
    P = np.load(hn / "feat_train.npz")
    assert list(P["ids"]) == [r["id"] for r in R]
    v = P["p"]
    X = load([hn / "crops" / f"{r['id']}.png" for r in R], 224)
    report = {"설정": {"주 초기화": "coco", "시드": a.seeds, "구성": [list(c[:3]) for c in CFG]}}

    # ---------- 1) 장소 5겹: 처음 보는 장소 (주 결과) ----------
    us = sorted(set(pl))
    fold = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(us))}  # clip_cascade_places 와 같은 나눔
    fd = np.array([fold[p] for p in pl])
    c = np.zeros(len(R))
    for k in range(5):
        t = fd == k
        log(f"장소 5겹 {k}: 학습 {int((~t).sum())}, 시험 {int(t.sum())}")
        (q,), _ = cnn_scores("coco", X[~t], y[~t].astype(int), pl[~t], [X[t]], dev, a.seeds, log)
        c[t] = q
    np.savez(out / "places_scores.npz", ids=[r["id"] for r in R], cnn=c, vlm=v, fold=fd)
    vok = v >= .7
    sm_places = [p for p in us if (y & (pl == p)).any()]

    def lost_places(keep):
        return sum(1 for p in sm_places if not (keep & y & (pl == p)).any())

    res = {"VLM 단독": {**counts(vok, y, kind), "연기 놓친 장소": lost_places(vok), "VLM 호출": "100%",
                      "AUC": round(H.auc(list(v[y]), list(v[~y])), 3)},
           "CNN 단독 0.5": {**counts(c >= .5, y, kind), "연기 놓친 장소": lost_places(c >= .5),
                          "AUC": round(H.auc(list(c[y]), list(c[~y])), 3)}}
    base_keep, base_rej = int((vok & y).sum()), int((~vok & ~y).sum())
    for kd, lo, hi, main_cfg in CFG:
        keep, use = cascade(kd, lo, hi, c, v)
        name = f"2단 {kd} {lo}~{hi}" if kd == "A" else f"2단 {kd} {hi}"
        r = {**counts(keep, y, kind), "연기 놓친 장소": lost_places(keep), "VLM 호출": f"{use.mean():.0%}",
             "평균 시간(어림)": f"{T_CNN + use.mean() * T_VLM:.1f}초", "주 설정": main_cfg}
        ok1 = int((keep & y).sum()) >= base_keep - 5
        ok2 = int((~keep & ~y).sum()) >= base_rej
        ok3 = lost_places(keep) <= lost_places(vok)
        r["기준"] = {"연기 남김": ok1, "헛탐지 거름": ok2, "놓친 장소": ok3, "통과": ok1 and ok2 and ok3}
        res[name] = r
    report["장소 5겹 (조각 2,025개, 연기 1,000개)"] = res
    for k, vv in res.items():
        log(f"[장소 5겹] {k} {json.dumps(vv, ensure_ascii=False)}")

    # ---------- 2) 평가셋, 150장 (참고) ----------
    if not a.skip_tests:
        tests = {}
        for nm, (_, crops, _) in H.TESTS.items():
            rows = H.test_rows(nm)
            tests[nm] = (rows, load([ROOT / crops / f"{r['id']}.png" for r in rows], 224))
        for init in ("coco", "smoke"):
            log(f"시험 세트용 학습 {init}")
            means, per = cnn_scores(init, X, y.astype(int), pl, [t[1] for t in tests.values()], dev, a.seeds, log)
            for (nm, (rows, _)), cm, cs in zip(tests.items(), means, per):
                vv = np.array([r["p_old"] for r in rows])
                yy = np.array([bool(r["smoke"]) for r in rows])
                kk = np.array([r["kind"] if r["kind"] in ("굴뚝연기", "안개연무") else "다른 곳" for r in rows])
                np.savez(out / f"{nm}_{init}_scores.npz", ids=[r["id"] for r in rows], cnn=cm, cnn_seeds=cs, vlm=vv)
                rr = {"VLM 단독": {**counts(vv >= .7, yy, kk), "VLM 호출": "100%"},
                      "CNN 단독 0.5": {**counts(cm >= .5, yy, kk), "AUC": round(H.auc(list(cm[yy]), list(cm[~yy])), 3)}}
                for kd, lo, hi, main_cfg in CFG:
                    keep, use = cascade(kd, lo, hi, cm, vv)
                    name = f"2단 {kd} {lo}~{hi}" if kd == "A" else f"2단 {kd} {hi}"
                    rr[name] = {**counts(keep, yy, kk), "VLM 호출": f"{use.mean():.0%}",
                                "평균 시간(어림)": f"{T_CNN + use.mean() * T_VLM:.1f}초"}
                report[f"{nm} ({init} 초기화)"] = rr
                for k2, v2 in rr.items():
                    log(f"[{nm} {init}] {k2} {json.dumps(v2, ensure_ascii=False)}")
    json.dump(report, open(out / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("끝")


if __name__ == "__main__":
    main()
