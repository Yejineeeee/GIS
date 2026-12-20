# -*- coding: utf-8 -*-
"""같은 영상의 두 프레임을 맞춰 놓고, 탐지 자리의 움직임으로 연기와 헛탐지를 가르는지 잰다. VLM 은 다시 돌리지 않는다.

    python tools/frame_motion.py prep <VS.zip>   # 탐지 좌표를 다시 구하고 이웃 프레임을 꺼낸다
    python tools/frame_motion.py feats
    python tools/frame_motion.py eval

정해 둔 것 (재기 전에 고정)
- 자료: tools/hardneg_probe.py 의 조각 2,025개(평가셋 장소와 150장 영상은 이미 빠져 있다) 중 같은 영상의
  310프레임 안에 다른 프레임이 있는 것. 새 장소 141개(헛탐지만)도 같은 조건으로 꺼내 따로 잰다
- 두 프레임을 ORB 와 호모그래피로 맞춘다(탐지 자리는 빼고). 맞는 점이 30개보다 적으면 버린다
- 특징은 탐지 상자와 그 둘레에서 같은 식으로 잰다: 밝기 차, 1-상관, 광류 크기와 방향, 윤곽 변화
- 분류기: 표준화 + 로지스틱 회귀(C=0.1), 장소 단위 5겹 교차검증
- 대조: 탐지 상자를 좌우로 뒤집은 자리(연기가 없는 배경)에서 같은 특징으로 같은 실험을 한다.
  대조로도 똑같이 갈리면 연기 움직임이 아니라 카메라나 촬영 간격의 차이를 배운 것이다
- 견주는 것: 지금 검증기 P(예) 0.7. 움직임+P(예) 는 교차검증 점수에서 연기를 같은 수만큼 남기는 문턱을 쓴다
- 성공: 굴뚝연기 거름이 지금보다 20%p 이상 늘고, 전체 헛탐지 거름이 줄지 않고,
  대조로 는 양이 움직임으로 는 양의 절반보다 작다
"""
import collections
import glob
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))
from hardneg_probe import Logit, nfc, place, test_keys, video  # noqa: E402
from lora_verifier import OLD, OUT, read, write  # noqa: E402
from lora_verifier_newplace import fix  # noqa: E402

D = ROOT / "runs" / "frame_motion"
MAXGAP = 310


def fno(n):
    return int(os.path.splitext(n)[0].split("_")[-1].rstrip("v"))


def vid(n):
    return "_".join(n.split("_")[:-1])


def cmd_prep():
    from PIL import Image
    from detect import Detector
    (D / "img").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(sys.argv[2])
    V, member = collections.defaultdict(list), {}
    for i in z.infolist():
        if i.filename.lower().endswith(".jpg") and "MACOSX" not in i.filename:
            nm = fix(os.path.basename(i.filename))
            V[vid(nm)].append(nm)
            member[nm] = i.filename

    def partner(name):
        c = [n for n in V.get(vid(name), []) if n != name and 0 < abs(fno(n) - fno(name)) <= MAXGAP]
        return min(c, key=lambda n: (abs(fno(n) - fno(name)), n)) if c else None
    ids = {}

    def get(nm):
        if nm not in ids:
            ids[nm] = f"{len(ids):04d}.jpg"
            (D / "img" / ids[nm]).write_bytes(z.read(member[nm]))
        return str(D / "img" / ids[nm])
    w = str(ROOT / "runs/smoke_1260_960/weights/best.pt")
    det, dneg = Detector(w, conf=0.05), Detector(w, conf=0.001)
    tr = {r["id"]: r for r in read(OLD / "train.jsonl")}
    ft = np.load(OLD / "feat_train.npz")
    P = dict(zip(ft["ids"].tolist(), ft["p"].tolist()))
    sp, sv = test_keys()
    rows, n, bad = [], 0, 0
    for split in ("train", "val"):
        for jpg in sorted(glob.glob(str(ROOT / "data/yolo_1260/images" / split / "*.jpg"))):
            name = nfc(Path(jpg).name)
            if place(name) in sp or video(name) in sv:
                continue
            n += 1
            q = partner(name)
            if q is None or not any(f"{n:04d}_{j}" in tr for j in range(5)):
                continue
            fr, _ = (det if name.startswith("Positive") else dneg).run(jpg, n)
            W, H = Image.open(jpg).size
            for j, d in enumerate(fr["detections"][:5]):
                r = tr.get(f"{n:04d}_{j}")
                if r is None:
                    continue
                if r["image"] != name or abs(r["score"] - d["score"]) > 0.02:
                    bad += 1
                    continue
                rows.append({"id": r["id"], "set": "old", "kind": r["kind"], "place": r["place"], "smoke": r["smoke"],
                             "p": P[r["id"]], "gap": abs(fno(q) - fno(name)), "size": [W, H], "bbox": d["bbox"],
                             "a": jpg, "b": get(q)})
            if n % 200 == 0:
                print(n, len(rows), "어긋남", bad, flush=True)
    # 새 장소 (지금 검증기 점수는 lora_verifier_test.py 에서 재 둔 것)
    S = {r["id"]: r["p"] for r in read(OUT / "test" / "score_base.jsonl") if r["set"] == "newplace"}
    crops = collections.defaultdict(list)
    for r in read(OUT / "newplace.jsonl"):
        crops[int(r["id"].split("_")[0])].append(r)
    d10, names = Detector(w), collections.defaultdict(list)
    for m in member:
        s = m.split("_")
        if len(s) > 5:
            names[(s[1], s[2], "_".join(s[3:5]))].append(m)
    for k, rs in sorted(crops.items()):      # 사진 이름을 안 남겨서 내용이 같은 것을 찾는다
        f = OUT / "newplace" / "images" / f"{k:04d}.jpg"
        data = f.read_bytes()
        c = [m for m in names[(rs[0]["kind"], rs[0]["place"], rs[0]["video"])]
             if z.getinfo(member[m]).file_size == len(data) and z.read(member[m]) == data]
        q = partner(c[0]) if c else None
        if q is None:
            continue
        fr, _ = d10.run(str(f), k)
        W, H = Image.open(f).size
        for r in rs:
            j = int(r["id"].split("_")[1])
            if j >= len(fr["detections"]) or abs(fr["detections"][j]["score"] - r["score"]) > 0.02:
                bad += 1
                continue
            rows.append({"id": "n" + r["id"], "set": "new", "kind": r["kind"], "place": r["place"], "smoke": False,
                         "p": S[r["id"]], "gap": abs(fno(q) - fno(c[0])), "size": [W, H],
                         "bbox": fr["detections"][j]["bbox"], "a": str(f), "b": get(q)})
    write(D / "pairs.jsonl", rows)
    print("어긋남", bad, collections.Counter((r["set"], r["smoke"], r["kind"]) for r in rows))


def cmd_feats():
    import cv2
    cv2.setRNGSeed(0)

    def rd(p):
        g = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_GRAYSCALE)
        return cv2.resize(g, (1280, round(1280 * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
    out, key, A, B = [], None, None, None
    for k, r in enumerate(read(D / "pairs.jsonl")):
        if key != (r["a"], r["b"]):
            key, A, B = (r["a"], r["b"]), rd(r["a"]), rd(r["b"])
        h, w = A.shape
        s = w / r["size"][0]
        x, y, bw, bh = (v * s for v in r["bbox"])
        x0, y0, x1, y1 = int(max(x, 0)), int(max(y, 0)), int(min(x + bw, w)), int(min(y + bh, h))
        if B.shape != A.shape or x1 - x0 < 6 or y1 - y0 < 6:
            out.append({"id": r["id"], "fail": "크기"})
            continue
        m = np.full(A.shape, 255, np.uint8)
        px, py = int((x1 - x0) * .25), int((y1 - y0) * .25)
        m[max(y0 - py, 0):y1 + py, max(x0 - px, 0):x1 + px] = 0
        orb = cv2.ORB_create(2000)
        ka, da = orb.detectAndCompute(A, m)
        kb, db = orb.detectAndCompute(B, None)
        inl, Hm = 0, None
        if da is not None and db is not None and len(da) > 1:
            g = [p[0] for p in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db, da, k=2)
                 if len(p) == 2 and p[0].distance < .75 * p[1].distance]
            if len(g) >= 30:
                Hm, mk = cv2.findHomography(np.float32([kb[t.queryIdx].pt for t in g]),
                                            np.float32([ka[t.trainIdx].pt for t in g]), cv2.RANSAC, 3.0)
                inl = int(mk.sum()) if Hm is not None else 0
        if inl < 30:
            out.append({"id": r["id"], "fail": "맞춤"})
            continue
        W = cv2.warpPerspective(B, Hm, (w, h), flags=cv2.INTER_LINEAR)
        ok = cv2.warpPerspective(np.full(B.shape, 1, np.uint8), Hm, (w, h)) > 0
        fl = cv2.calcOpticalFlowFarneback(A, W, None, .5, 3, 21, 3, 5, 1.1, 0)
        lap = [np.abs(cv2.Laplacian(t, cv2.CV_32F)) for t in (A, W)]

        def region(x0, y0, x1, y1):
            sl = (slice(y0, y1), slice(x0, x1))
            if ok[sl].mean() < .9:
                return None
            a, b = A[sl].astype(np.float32), W[sl].astype(np.float32)
            f = fl[sl].reshape(-1, 2)
            mag = np.hypot(f[:, 0], f[:, 1])
            mean = f.mean(0)
            c = np.corrcoef(a.ravel(), b.ravel())[0, 1] if a.std() > 1 and b.std() > 1 else 1.0
            return [np.log1p(np.abs(a - b).mean()), 1 - c, np.log1p(np.median(mag)), np.log1p(np.percentile(mag, 90)),
                    -mean[1], abs(mean[0]), np.hypot(*mean) / (mag.mean() + 1e-3), b.mean() - a.mean(),
                    np.log((lap[1][sl].mean() + .5) / (lap[0][sl].mean() + .5))]

        def feats(x0, y0, x1, y1):
            p, q = max(int((x1 - x0) * .5), 10), max(int((y1 - y0) * .5), 10)
            u = region(x0, y0, x1, y1)
            v = region(max(x0 - p, 0), max(y0 - q, 0), min(x1 + p, w), min(y1 + q, h))
            if u is None or v is None:
                return None
            return [float(t) for t in u + v] + [float(a - b) for a, b in zip(u, v)]
        F = feats(x0, y0, x1, y1)
        cx0, cx1 = w - x1, w - x0
        C = feats(cx0, y0, cx1, y1) if (cx1 < x0 or cx0 > x1) else None
        out.append({"id": r["id"], "inl": inl, "f": F, "c": C} if F else {"id": r["id"], "fail": "화면 밖"})
        if k % 100 == 0:
            print(k, flush=True)
    write(D / "feats.jsonl", out)
    print(collections.Counter(r.get("fail", "됨") for r in out))


def folds(places, k=5):
    ps = sorted(set(places))
    rng = np.random.default_rng(0)
    m = {p: i % k for i, p in enumerate(rng.permutation(ps))}
    return np.array([m[p] for p in places])


def oof(X, y, fd):
    q = np.zeros(len(y))
    for k in sorted(set(fd)):
        t = fd == k
        q[t] = Logit(0.1).fit(X[~t], y[~t]).proba(X[t])
    return q


def lp(rs):
    p = np.clip(np.array([r["p"] for r in rs]), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))[:, None]


def cmd_eval():
    F = {r["id"]: r for r in read(D / "feats.jsonl")}
    R = [dict(r, **F[r["id"]]) for r in read(D / "pairs.jsonl")]
    for k, v in sorted(collections.Counter((r["set"], r["smoke"], r["kind"], r.get("fail", "됨")) for r in R).items()):
        print("  ", k, v)
    use = [r for r in R if "fail" not in r and r["set"] == "old" and r["c"]]
    new = [r for r in R if "fail" not in r and r["set"] == "new"]
    X, C, L = np.array([r["f"] for r in use]), np.array([r["c"] for r in use]), lp(use)
    y = np.array([r["smoke"] for r in use], int)
    fd = folds([r["place"] for r in use])
    p = np.array([r["p"] for r in use])
    keep = int(((p >= .7) & (y == 1)).sum())
    kinds = np.array([r["kind"] if r["kind"] in ("굴뚝연기", "안개연무", "구름") else "다른 곳" for r in use])
    print("쓴 것", len(use), "연기", y.sum(), "장소", len({r["place"] for r in use}), "겹마다(연기, 아님)",
          [(int(y[fd == k].sum()), int((y[fd == k] == 0).sum())) for k in range(5)])
    print("프레임 간격 중앙: 연기", np.median([r["gap"] for r in use if r["smoke"]]),
          {k: float(np.median([r["gap"] for r, kk in zip(use, kinds) if kk == k and not r["smoke"]])) for k in sorted(set(kinds))})
    rep = {}
    for nm, q, tau in (("지금 P(예) 0.7", p, .7), ("움직임만", oof(X, y, fd), None), ("대조만", oof(C, y, fd), None),
                       ("P(예)+움직임", oof(np.hstack([L, X]), y, fd), None),
                       ("P(예)+대조", oof(np.hstack([L, C]), y, fd), None), ("P(예)만 다시 맞춤", oof(L, y, fd), None)):
        if tau is None:
            tau = np.sort(q[y == 1])[::-1][keep - 1]
        a = (q[y == 1][:, None] > q[y == 0]).mean() + .5 * (q[y == 1][:, None] == q[y == 0]).mean()
        rep[nm] = {"auc": round(float(a), 3), "연기": f"{int((q[y == 1] >= tau).sum())}/{int(y.sum())}",
                   "헛탐지 거름": f"{int((q[y == 0] < tau).sum())}/{int((y == 0).sum())}"}
        for k in ("굴뚝연기", "안개연무", "구름", "다른 곳"):
            i = (y == 0) & (kinds == k)
            rep[nm][k] = f"{int((q[i] < tau).sum())}/{int(i.sum())}"
        print(nm, json.dumps(rep[nm], ensure_ascii=False))
    if new:
        XL = np.hstack([L, X])
        o = oof(XL, y, fd)
        tau = np.sort(o[y == 1])[::-1][keep - 1]
        q = Logit(0.1).fit(XL, y).proba(np.hstack([lp(new), np.array([r["f"] for r in new])]))
        for k in ("굴뚝연기", "안개연무", "구름"):
            i = [j for j, r in enumerate(new) if r["kind"] == k]
            print("새 장소", k, len(i), "지금 거름", sum(new[j]["p"] < .7 for j in i), "움직임 더함", int(sum(q[j] < tau for j in i)),
                  dict(collections.Counter(new[j]["place"] for j in i)))
    json.dump(rep, open(D / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"prep": cmd_prep, "feats": cmd_feats, "eval": cmd_eval}[sys.argv[1]]()
