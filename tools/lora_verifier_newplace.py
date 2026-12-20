# -*- coding: utf-8 -*-
"""AI Hub 71330 의 학습, 평가에 한 번도 쓰지 않은 장소의 오탐 사진(구름, 안개연무, 굴뚝연기)으로 시험 세트를 만든다.
사진은 VS.zip 에서 목록만 꺼낸다. 탐지는 CPU 로 돌린다(학습과 GPU 를 나누지 않으려고).

    python tools/lora_verifier_newplace.py <VS.zip>

- 장소 이름이 쓴 장소와 앞부분이 겹치면(예: 강릉시옥천면 과 강릉시옥천면계곡) 뺀다
- 영상마다 고르게 몇 장만: 안개연무 8장, 굴뚝연기 2장, 구름 2장. 장소마다 많아야 100장(구름 40장)
- 탐지와 조각은 평가셋과 같다 (conf 0.10, 사방 25%, 짧은 변은 사진 너비의 1/6)
- 탐지가 있는 조각은 전부 헛탐지다(사진에 산불 연기가 없음). 연기 남김은 이 세트로 재지 않는다
"""
import collections
import json
import random
import shutil
import sys
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))
from lora_verifier import OUT, write  # noqa: E402

PER_VIDEO = {"안개연무": 8, "굴뚝연기": 2, "구름": 2}
PER_PLACE = {"안개연무": 100, "굴뚝연기": 100, "구름": 40}
USED = ("yolo_1260", "yolo_mix", "yolo_mix240", "large_smoke", "large_val", "val_252", "eval_100", "eval_100_v2",
        "situation_150")


def fix(s):
    try:
        s = s.encode("cp437").decode("utf8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return unicodedata.normalize("NFC", s)


def key(name):
    p = fix(Path(name).name).split("_")
    return (p[0], p[1], p[2], "_".join(p[3:5])) if len(p) > 4 else None


def main():
    import torch
    torch.set_num_threads(4)
    used = set()
    for d in USED:
        for f in (ROOT / "data" / d).rglob("*.jpg"):
            k = key(f.name)
            if k:
                used.add(k[2])
    z = zipfile.ZipFile(sys.argv[1])
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in z.infolist():
        if i.is_dir() or "MACOSX" in i.filename or not i.filename.lower().endswith(".jpg"):
            continue
        k = key(i.filename)
        if not k or k[0] != "NegativeDB":
            continue
        if any(k[2].startswith(u) or u.startswith(k[2]) for u in used):
            continue
        by[(k[1], k[2])][k[3]].append(i.filename)
    rng, todo = random.Random(0), []
    for (kind, place), vids in sorted(by.items()):
        pick = []
        for v, fs in sorted(vids.items()):
            fs = sorted(fs)
            n = min(PER_VIDEO[kind], len(fs))
            pick += [(v, fs[(2 * j + 1) * len(fs) // (2 * n)]) for j in range(n)]
        rng.shuffle(pick)
        todo += [(kind, place, v, f) for v, f in pick[: PER_PLACE[kind]]]
    print("사진", len(todo), collections.Counter(t[0] for t in todo), flush=True)

    from PIL import Image
    from detect import Detector
    from vlm_client import crop_det
    D = OUT / "newplace"
    (D / "images").mkdir(parents=True, exist_ok=True)
    (D / "crops").mkdir(exist_ok=True)
    det = Detector(str(ROOT / "runs/smoke_1260_960/weights/best.pt"))
    old = det.model.predict
    det.model.predict = lambda *x, **kw: old(*x, device="cpu", **kw)
    rows, imgs = [], []
    for n, (kind, place, video, name) in enumerate(todo):
        jpg = D / "images" / f"{n:04d}.jpg"
        if not jpg.is_file():
            with z.open(name) as s, open(jpg, "wb") as o:
                shutil.copyfileobj(s, o)
        frame, _ = det.run(str(jpg), n)
        img = Image.open(jpg).convert("RGB")
        ds = frame["detections"]
        imgs.append({"n": n, "kind": kind, "place": place, "video": video, "dets": len(ds)})
        for j, d in enumerate(ds):
            png = D / "crops" / f"{n:04d}_{j}.png"
            crop_det(img, d["bbox"], min_side=max(160, img.size[0] // 6)).save(png)
            rows.append({"id": f"{n:04d}_{j}", "png": str(png), "kind": kind, "place": place, "video": video,
                         "score": d["score"], "smoke": False})
        if n % 100 == 0:
            print(n, len(rows), flush=True)
    write(OUT / "newplace.jsonl", rows)
    write(OUT / "newplace_images.jsonl", imgs)
    for kd in PER_VIDEO:
        im = [i for i in imgs if i["kind"] == kd]
        print(kd, "사진", len(im), "장소", len({i["place"] for i in im}), "영상", len({i["video"] for i in im}),
              "| 탐지 있는 사진", sum(i["dets"] > 0 for i in im), "탐지", sum(i["dets"] for i in im),
              "탐지 있는 장소", {p: c for p, c in collections.Counter(r["place"] for r in rows if r["kind"] == kd).items()})


if __name__ == "__main__":
    main()
