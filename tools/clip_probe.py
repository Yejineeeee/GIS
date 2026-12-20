# -*- coding: utf-8 -*-
"""VLM 대신 CLIP, SigLIP 이미지 특징 위의 선형 탐침으로 연기를 확인하면 어떤지 잰다. 검증기는 바꾸지 않는다.

    python tools/clip_probe.py feats    # GPU 로 특징을 뽑는다 (모델은 미리 내려받아 둔다)
    python tools/clip_probe.py eval
    python tools/clip_probe.py speed    # CPU 4스레드 한 번

정해 둔 것 (재기 전에 고정)
- 학습 조각 2,025개와 시험 조각(평가셋 177, 150장 165)은 tools/hardneg_probe.py 와 같은 것
- 특징은 이미지 임베딩(L2 정규화 안 함), 분류기는 hardneg_probe.Logit, C=0.01, 문턱 0.5.
  VLM 선형 탐침(feat_*.npz 의 last)도 같은 설정이다
- 제로샷 문구: "a photo of wildfire smoke" / "a photo without smoke". 문턱은 두 문구의 softmax 0.5
- 지금 검증기는 문턱 0.7. 문턱이 다르므로, 연기를 지금 검증기와 같은 수만큼 남기는 자리의 헛탐지 거름도 잰다.
  이 값은 시험셋에서 문턱을 정하므로 순위만 비교하는 참고값이다
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))
from hardneg_probe import TESTS, Logit, summarize, test_rows  # noqa: E402

OLD = ROOT / "runs" / "hardneg"
D = ROOT / "runs" / "clip_probe"
MODELS = {"clip": "openai/clip-vit-base-patch16", "siglip": "google/siglip-base-patch16-224"}
REV = {"clip": "57c216476eefef5ab752ec549e440a49ae4ae5f3", "siglip": "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"}
TEXTS = ["a photo of wildfire smoke", "a photo without smoke"]


def load(nm, dev):
    from transformers import AutoModel, AutoImageProcessor
    m = AutoModel.from_pretrained(MODELS[nm], local_files_only=True, revision=REV[nm]).eval().to(dev)
    return m, AutoImageProcessor.from_pretrained(MODELS[nm], local_files_only=True, revision=REV[nm])


def vec(o):
    return o if hasattr(o, "shape") else o.pooler_output


def cmd_feats():
    import torch
    from PIL import Image
    from transformers import AutoTokenizer
    D.mkdir(parents=True, exist_ok=True)
    sets = {"train": [(r["id"], OLD / "crops" / f"{r['id']}.png")
                      for r in map(json.loads, open(OLD / "train.jsonl", encoding="utf-8"))]}
    for nm in TESTS:
        sets[nm] = [(r["id"], ROOT / TESTS[nm][1] / f"{r['id']}.png") for r in test_rows(nm)]
    for nm in MODELS:
        m, pr = load(nm, "cuda")
        if nm == "clip":
            inp = dict(AutoTokenizer.from_pretrained(MODELS[nm], local_files_only=True, revision=REV[nm])(
                TEXTS, return_tensors="pt", padding=True))
        else:                                   # sentencepiece 없이 tokenizer.json 을 바로 쓴다. 끝과 채움은 </s>(1)
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer
            t = Tokenizer.from_file(hf_hub_download(MODELS[nm], "tokenizer.json", revision=REV[nm], local_files_only=True))
            ids = [[i for i in t.encode(x).ids if i != 1] + [1] for x in TEXTS]
            print([t.decode(i) for i in ids], ids)
            inp = {"input_ids": torch.tensor([(i + [1] * 64)[:64] for i in ids])}
        with torch.inference_mode():
            tx = vec(m.get_text_features(**{k: v.to("cuda") for k, v in inp.items()})).float().cpu().numpy()
            out = {"text": tx, "scale": float(m.logit_scale.exp())}
            for s, items in sets.items():
                F = []
                for k in range(0, len(items), 32):
                    im = [Image.open(p).convert("RGB") for _, p in items[k:k + 32]]
                    F.append(vec(m.get_image_features(**pr(images=im, return_tensors="pt").to("cuda"))).float().cpu().numpy())
                out[s], out[s + "_ids"] = np.concatenate(F), np.array([i for i, _ in items])
                print(nm, s, out[s].shape, flush=True)
        np.savez_compressed(D / f"feat_{nm}.npz", **out)
        del m
        torch.cuda.empty_cache()


def zero(F, s):
    n = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    z = float(F["scale"]) * n(F[s]) @ n(F["text"]).T
    return 1 / (1 + np.exp(-(z[:, 0] - z[:, 1])))


def same_keep(rows, q, k):
    """연기를 k 개 남기는 문턱에서 거른 헛탐지 수."""
    y = np.array([r["smoke"] for r in rows])
    t = np.sort(q[y])[::-1][k - 1]
    return f"{int((q[~y] < t).sum())}/{int((~y).sum())} (연기 {int((q[y] >= t).sum())})"


def cmd_eval():
    y = np.array([json.loads(l)["smoke"] for l in open(OLD / "train.jsonl", encoding="utf-8")], int)
    vlm = {s: np.load(OLD / f"feat_{s}.npz") for s in ("train", "eval", "mix150")}
    rep = {}
    rows = {s: test_rows(s) for s in TESTS}
    Q = {"지금 검증기 (VLM)": ({s: np.array([r["p_old"] for r in rows[s]]) for s in TESTS}, 0.7),
         "VLM 선형 탐침": ({s: Logit(0.01).fit(vlm["train"]["last"], y).proba(vlm[s]["last"]) for s in TESTS}, 0.5)}
    for nm in MODELS:
        F = np.load(D / f"feat_{nm}.npz")
        for s in TESTS:
            assert list(F[s + "_ids"]) == [r["id"] for r in rows[s]]
        clf = Logit(0.01).fit(F["train"], y)
        Q[f"{nm} 선형 탐침"] = ({s: clf.proba(F[s]) for s in TESTS}, 0.5)
        Q[f"{nm} 제로샷"] = ({s: zero(F, s) for s in TESTS}, 0.5)
    for nm, (q, tau) in Q.items():
        for s in TESTS:
            k = int(sum(r["smoke"] and r["p_old"] >= 0.7 for r in rows[s]))
            rep[f"{nm} {s}"] = dict(summarize(rows[s], q[s], tau), **{"연기 같은 수 남길 때 헛탐지": same_keep(rows[s], q[s], k)})
            print(nm, s, json.dumps(rep[f"{nm} {s}"], ensure_ascii=False))
    # 평가셋 AUC 차이 (사진 단위 부트스트랩, 지금 검증기 기준)
    rng = np.random.default_rng(0)
    for s in TESTS:
        im = np.array([r["image"] for r in rows[s]])
        sm = np.array([r["smoke"] for r in rows[s]])
        u = np.unique(im)
        idx = {i: np.where(im == i)[0] for i in u}

        def auc(q, ii):
            p, n = q[ii][sm[ii]], q[ii][~sm[ii]]
            return (p[:, None] > n).mean() + .5 * (p[:, None] == n).mean()
        for nm, (q, _) in Q.items():
            if nm.startswith("지금"):
                continue
            d = []
            for _ in range(1000):
                ii = np.concatenate([idx[i] for i in rng.choice(u, len(u))])
                if sm[ii].any() and (~sm[ii]).any():
                    d.append(auc(q[s], ii) - auc(Q["지금 검증기 (VLM)"][0][s], ii))
            rep[f"AUC 차이 {nm} {s}"] = [round(float(v), 3) for v in np.percentile(d, [2.5, 97.5])]
            print("AUC 차이(지금 검증기 대비) 95%", nm, s, rep[f"AUC 차이 {nm} {s}"])
    np.savez_compressed(D / "scores.npz", **{f"{nm}|{s}": q[s] for nm, (q, _) in Q.items() for s in TESTS})
    json.dump(rep, open(D / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def cmd_speed():
    import torch
    from PIL import Image
    torch.set_num_threads(4)
    im = [Image.open(OLD / "crops" / f"{json.loads(l)['id']}.png").convert("RGB")
          for l in list(open(OLD / "train.jsonl", encoding="utf-8"))[:30]]
    for nm in MODELS:
        m, pr = load(nm, "cpu")
        t = []
        with torch.inference_mode():
            for i in im:
                s = time.perf_counter()
                m.get_image_features(**pr(images=i, return_tensors="pt"))
                t.append(time.perf_counter() - s)
        print(nm, "CPU 1회", round(float(np.median(t[5:])), 3), "초, 이미지 인코더 파라미터",
              round(sum(p.numel() for p in m.vision_model.parameters()) / 1e6, 1), "M")


if __name__ == "__main__":
    {"feats": cmd_feats, "eval": cmd_eval, "speed": cmd_speed}[sys.argv[1]]()
