# -*- coding: utf-8 -*-
"""후보 검증기(Qwen2.5-VL-3B, 4bit)를 LoRA 로 학습한다. 오탐 조각은 tools/lora_verifier.py prep 로 먼저 만든다.

    python tools/lora_verifier_train.py prepgt            # Pyro-SDIS 연기 조각 (사람이 그린 박스)
    python tools/lora_verifier_train.py split             # 학습/검증 나누기 (장소 단위)
    python tools/lora_verifier_train.py train --set A     # 기존 조각만
    python tools/lora_verifier_train.py train --set B     # 기존 조각 + Pyro-SDIS

정한 것 (시험하기 전에 고정)
- 질문, 조각 자르기, 4bit 설정은 지금 검증기와 같다
- 문턱은 0.5 (학습 때 연기와 헛탐지의 무게를 같게 맞춘다). 지금 검증기는 0.7
- 저장본은 AI Hub 검증 장소의 AUC 로만 고른다. Pyro-SDIS 검증 카메라는 고르는 데 쓰지 않는다
- 성공 기준(평가셋): 연기 남김 126/131 이상, 헛탐지 거름 43/46 이상, 연기 사진 속 다른 곳 38/40 이상
- 평가셋과 150장은 A, B 학습이 모두 끝난 뒤 한 번만 잰다
"""
import argparse
import collections
import io
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))
from lora_verifier import OLD, OUT, PYRO, read, site, write  # noqa: E402

EVAL_EVERY = 800


def cmd_prepgt(a):
    """탐지기는 Pyro-SDIS 의 작은 연기를 거의 못 찾는다. 연기 조각은 사람이 그린 박스로 자른다.
    카메라마다 12장까지, 같은 시각대는 한 장, 박스 하나씩. 모두 a.n 장까지."""
    import polars as pl
    from PIL import Image
    from vlm_client import crop_det
    crops = OUT / "pyro_crops"
    lf = pl.scan_parquet([str(p) for p in sorted(PYRO.glob("*.parquet"))])
    meta = lf.select("annotations", "camera", "date").collect().with_row_index("i")
    by = collections.defaultdict(list)
    for r in meta.iter_rows(named=True):
        if (r["annotations"] or "").strip():
            by[r["camera"]].append(r)
    rng, pos = random.Random(1), []
    for c in sorted(by):
        seen, pick = set(), by[c][:]
        rng.shuffle(pick)
        for r in pick:
            if r["date"][:13] not in seen and len(seen) < 12:
                seen.add(r["date"][:13])
                pos.append(r)
    rng.shuffle(pos)
    want = {r["i"]: r for r in pos[: a.n]}
    rows, ids = [], sorted(want)
    for k in range(0, len(ids), 100):
        part = lf.with_row_index("i").filter(pl.col("i").is_in(ids[k:k + 100])).select("i", "image").collect()
        for x in part.iter_rows(named=True):
            r = want[x["i"]]
            img = Image.open(io.BytesIO(x["image"]["bytes"])).convert("RGB")
            W, H = img.size
            cx, cy, w, h = map(float, rng.choice(r["annotations"].strip().splitlines()).split()[1:5])
            cid = f"g{x['i']:05d}"
            box = ((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H)
            crop_det(img, box, min_side=max(160, W // 6)).save(crops / f"{cid}.png")
            rows.append({"id": cid, "kind": "연기박스", "place": site(r["camera"]), "score": None, "smoke": True,
                         "side": round(max(w * W, h * H))})
    write(OUT / "pyro_gt.jsonl", rows)
    print(len(rows), "장소", len({r["place"] for r in rows}))


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def cmd_split(a):
    """장소 단위로 나눈다. AI Hub 검증은 종류마다 장소를 하나 이상 뺀 것."""
    old = [dict(r, png=str(OLD / "crops" / f"{r['id']}.png"), src="aihub") for r in read(OLD / "train.jsonl")]
    py = [r for r in read(OUT / "pyro_all.jsonl") if not r["smoke"]] + read(OUT / "pyro_gt.jsonl")
    py = [dict(r, png=str(OUT / "pyro_crops" / f"{r['id']}.png"), src="pyro") for r in py]
    rng = random.Random(0)
    val_places = set()
    cnt = collections.defaultdict(collections.Counter)
    for r in old:
        cnt["연기" if r["smoke"] else r["kind"]][r["place"]] += 1
    for kd in ("구름", "굴뚝연기", "안개연무", "연기"):
        c, tot = cnt[kd], sum(cnt[kd].values())
        got = 0
        pl = [p for p in sorted(c) if c[p] <= 0.25 * tot]      # 큰 장소 하나를 통째로 빼지 않는다
        rng.shuffle(pl)
        for p in pl:
            if got >= 0.12 * tot:
                break
            val_places.add(p)
            got += c[p]
    sites = sorted({r["place"] for r in py})
    rng.shuffle(sites)
    py_val = set(sites[: max(1, len(sites) // 5)])
    va = [r for r in old if r["place"] in val_places]
    vp = [r for r in py if r["place"] in py_val]
    rng.shuffle(vp)
    write(OUT / "val_aihub.jsonl", va)
    write(OUT / "val_pyro.jsonl", vp[:300])
    write(OUT / "train_A.jsonl", [r for r in old if r["place"] not in val_places])
    write(OUT / "train_B.jsonl", [r for r in old if r["place"] not in val_places]
          + [r for r in py if r["place"] not in py_val])
    for nm in ("train_A", "train_B", "val_aihub", "val_pyro"):
        rs = read(OUT / f"{nm}.jsonl")
        print(nm, len(rs), dict(collections.Counter((r["src"], r["smoke"]) for r in rs)),
              dict(collections.Counter(r["kind"] for r in rs if not r["smoke"])), "장소", len({r["place"] for r in rs}))


class Net:
    """4bit 검증기에 LoRA(q_proj, v_proj)를 직접 붙인다. peft 는 쓰지 않는다."""

    def __init__(self, r=8, alpha=16, lora=True):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        from vlm_client import MODEL_ID, VERIFY_PX
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.pr = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=True)
        self.pr.image_processor.max_pixels, self.pr.image_processor.min_pixels = VERIFY_PX * VERIFY_PX, 256 * 256
        self.m = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, quantization_config=q, device_map="cuda:0", dtype=torch.bfloat16, local_files_only=True)
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.lora = {}

        class Lora(nn.Module):
            def __init__(s, b):
                super().__init__()
                s.b, s.s = b, alpha / r
                s.A = nn.Parameter(torch.randn(r, b.in_features, device="cuda") * 0.01)
                s.B = nn.Parameter(torch.zeros(b.out_features, r, device="cuda"))

            def forward(s, x):
                with torch.autocast("cuda", torch.bfloat16):
                    return s.b(x) + F.linear(F.linear(x, s.A), s.B) * s.s
        if lora:
            for n, mod in list(self.m.named_modules()):
                if "language_model" in n and n.endswith(("q_proj", "v_proj")):
                    head, tail = n.rsplit(".", 1)
                    new = Lora(mod)
                    setattr(self.m.get_submodule(head), tail, new)
                    self.lora[n + ".A"], self.lora[n + ".B"] = new.A, new.B

    def logit(self, img):
        """예 - 아니오 의 로짓 차. sigmoid 하면 지금 검증기의 P(예) 와 같다."""
        from vlm_client import VERIFY_NO, VERIFY_PROMPT, VERIFY_YES
        msg = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": VERIFY_PROMPT}]}]
        inp = self.pr.apply_chat_template(msg, add_generation_prompt=True, tokenize=True,
                                          return_dict=True, return_tensors="pt").to("cuda")
        z = self.m(**inp, logits_to_keep=1).logits[0, -1].float()
        return z[VERIFY_YES] - z[VERIFY_NO]

    def score(self, rows):
        import torch
        from PIL import Image
        self.m.eval()
        with torch.inference_mode():
            out = [float(torch.sigmoid(self.logit(Image.open(r["png"]).convert("RGB")))) for r in rows]
        self.m.train()
        return out

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.lora.items()}

    def load(self, st):
        import torch
        with torch.no_grad():
            for k, v in self.lora.items():
                v.copy_(st[k])


def report(rows, q, tau):
    pos = [s for r, s in zip(rows, q) if r["smoke"]]
    neg = [s for r, s in zip(rows, q) if not r["smoke"]]
    return {"auc": round(auc(pos, neg), 4), "남김": f"{sum(s >= tau for s in pos)}/{len(pos)}",
            "거름": f"{sum(s < tau for s in neg)}/{len(neg)}"}


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageOps
    D = OUT / f"set_{a.set}{a.tag}"
    D.mkdir(exist_ok=True)
    tr = read(OUT / f"train_{a.set}.jsonl")
    va = {n: read(OUT / f"val_{n}.jsonl") for n in ("aihub", "pyro")}
    torch.manual_seed(a.seed)
    net = Net()
    ps = list(net.lora.values())
    net.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net.m.config.use_cache = False
    net.m.train()
    c = collections.Counter((r["src"], r["smoke"]) for r in tr)      # 출처 안에서 연기와 헛탐지의 무게를 같게
    n_src = collections.Counter(r["src"] for r in tr)
    wt = {k: n_src[k[0]] / (2 * v) for k, v in c.items()}
    total = min(a.epochs * len(tr), a.max_steps or 10 ** 9) // a.acc
    opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=0.0)

    def sched(u):
        return min(1, (u + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(1, u / total)))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, sched)
    step = 0
    log = open(D / "log.txt", "a", encoding="utf-8")

    def say(*x):
        t = " ".join(str(v) for v in x)
        print(t, flush=True)
        log.write(t + "\n")
        log.flush()
    ck = D / "last.pt"
    if ck.is_file():
        st = torch.load(ck, map_location="cpu", weights_only=True)
        net.load(st["lora"])
        opt.load_state_dict(st["opt"])
        sch.load_state_dict(st["sch"])
        step = st["step"]
        say("이어서", step)

    def check():
        tau = 0.7 if step == 0 else 0.5
        res = {n: report(rs, net.score(rs), tau) for n, rs in va.items()}
        say("검증", step, json.dumps(res, ensure_ascii=False))
        with open(D / "val.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, **res}, ensure_ascii=False) + "\n")
        torch.save(net.state(), D / f"lora_{step:05d}.pt")
        torch.save({"lora": net.state(), "opt": opt.state_dict(), "sch": sch.state_dict(), "step": step}, D / "tmp.pt")
        (D / "tmp.pt").replace(ck)
    say("학습", a.set, len(tr), {str(k): round(v, 2) for k, v in wt.items()}, "갱신", total)
    if step == 0 and not a.max_steps:
        check()
    last = total * a.acc
    t0, ls = time.time(), []
    while step < last:
        ep, k = divmod(step, len(tr))
        order = list(range(len(tr)))
        random.Random(a.seed * 100 + ep).shuffle(order)
        r = tr[order[k]]
        img = Image.open(r["png"]).convert("RGB")
        if random.Random(a.seed * 10 ** 6 + step).random() < 0.5:
            img = ImageOps.mirror(img)
        z = net.logit(img)
        loss = F.binary_cross_entropy_with_logits(z, z.new_tensor(float(r["smoke"]))) * wt[(r["src"], r["smoke"])]
        if not torch.isfinite(loss):
            say("비정상 손실", step, r["id"])
            raise SystemExit(1)
        (loss / a.acc).backward()
        ls.append(loss.item())
        step += 1
        if step % a.acc == 0:
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()
        if step % 80 == 0:
            say(step, "/", last, "손실", round(sum(ls[-80:]) / len(ls[-80:]), 4), "초/장",
                round((time.time() - t0) / len(ls), 2), "MB", torch.cuda.max_memory_reserved() // 2 ** 20)
        if step % EVAL_EVERY == 0 or step == last:
            check()
    say("끝")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepgt")
    p.add_argument("--n", type=int, default=1000)
    sub.add_parser("split")
    p = sub.add_parser("train")
    p.add_argument("--set", choices=["A", "B"], required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--acc", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0)
    a = ap.parse_args()
    {"prepgt": cmd_prepgt, "split": cmd_split, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
