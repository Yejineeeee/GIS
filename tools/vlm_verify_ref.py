# -*- coding: utf-8 -*-
"""후보 검증기에 정답을 아는 비슷한 조각을 참고로 주면 나아지는지 본다 (WBS 4.7 ③ 보충).

검증기는 탐지 조각 하나만 보고 "연기가 있는가"를 답한다(tools/vlm_verify.py). 정답을 아는
다른 조각 중 생김새가 비슷한 것을 찾아 함께 주면(검색으로 예시를 붙이는 방식) 굴뚝연기나
안개 같은 남은 헛탐지를 더 거르는지 잰다.

    python tools/vlm_verify_ref.py
    python tools/vlm_verify_ref.py --report-only

참고 조각은 다른 세트에서만 가져온다. 평가셋 100장(모래고개입구, 장현동)의 조각을 물을 때는
장소를 섞은 150장의 조각이 참고이고, 그 반대도 같다. 두 세트는 촬영 장소가 겹치지 않는다.
비슷한 정도는 같은 VLM 의 시각 특징(조각마다 평균, 코사인)으로 잰다. 다른 모델은 받지 않는다.

비교하는 것
    base   지금 검증기 값(저장된 P(예))
    knn    VLM 없이, 가장 비슷한 참고 조각 k 개 중 연기의 비율
    hint   질문 앞에 "비슷한 다른 사진 k 장 중 n 장이 연기였다"를 글로 붙인다
    shots  가장 비슷한 연기 조각 하나와 연기 아닌 조각 하나를 정답과 함께 사진으로 먼저 보여 준다.
           보여 주는 순서를 바꿔 두 번 묻고 평균한다
    fuse   base 와 knn 을 그냥 평균한다(VLM 을 다시 부르지 않는다)

hint 가 knn 과 같은 값을 내면 VLM 은 받은 글을 옮긴 것이고, fuse 보다 낫지 않으면 참고를
VLM 에 넣는 것이 단순히 합치는 것보다 나을 것이 없다는 뜻이다.
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))

from vlm_verify_ffvlm import SETS, auc, load_dets  # noqa: E402

OUT_PX = 448
Q = "이 사진에 연기가 있는가. 예 또는 아니오로만 답하라."


class Ref:
    def __init__(self):
        import torch
        from vlm_pick import Picker
        self.torch = torch
        self.p = Picker()
        self.p.processor.image_processor.max_pixels = OUT_PX * OUT_PX
        tok = self.p.processor.tokenizer
        self.yes = tok.encode("예", add_special_tokens=False)[0]
        self.no = tok.encode("아니오", add_special_tokens=False)[0]

    def embed(self, image):
        ip = self.p.processor.image_processor(images=[image], return_tensors="pt")
        with self.torch.inference_mode():
            o = self.p.model.get_image_features(
                ip["pixel_values"].to(self.p.model.device, self.p.model.dtype),
                ip["image_grid_thw"].to(self.p.model.device))
        f = o.pooler_output if hasattr(o, "pooler_output") and o.pooler_output is not None else o
        f = f[0] if isinstance(f, (list, tuple)) else f
        v = f.float().mean(0)
        return (v / v.norm()).cpu()

    def p_yes(self, content):
        inp = self.p.processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(self.p.model.device)
        with self.torch.inference_mode():
            pr = self.torch.softmax(self.p.model(**inp).logits[0, -1].float(), -1)
        y, n = float(pr[self.yes]), float(pr[self.no])
        return y / (y + n + 1e-12)


def neighbors(rows, emb, k):
    """조각마다 다른 세트에서 비슷한 순서로 [(인덱스, 유사도)] 를 낸다."""
    import torch
    out = {}
    for s in SETS:
        qi = [i for i, r in enumerate(rows) if r["set"] == s]
        pi = [i for i, r in enumerate(rows) if r["set"] != s]
        sim = torch.stack([emb[i] for i in qi]) @ torch.stack([emb[i] for i in pi]).T
        for a, i in enumerate(qi):
            order = sim[a].argsort(descending=True).tolist()
            out[i] = [(pi[b], float(sim[a, b])) for b in order]
    return out


def run(a, rows, out):
    import torch
    from PIL import Image
    ref = Ref()
    cache = out.parent / "emb.pt"
    if cache.is_file():
        emb = torch.load(cache)
    else:
        emb = []
        for i, r in enumerate(rows):
            emb.append(ref.embed(Image.open(r["crop"]).convert("RGB")))
            if i % 100 == 0:
                print("특징", i, "/", len(rows), flush=True)
        torch.save(emb, cache)
    nb = neighbors(rows, emb, a.k)
    done = {}
    if out.is_file():
        for line in open(out, encoding="utf-8"):
            d = json.loads(line)
            done[d["idx"]] = d
    with open(out, "a", encoding="utf-8") as fo:
        for i, r in enumerate(rows):
            if i in done or r.get("_skip"):
                continue
            top = nb[i][: a.k]
            n_smoke = sum(rows[j]["smoke"] for j, _ in top)
            pos = next(j for j, _ in nb[i] if rows[j]["smoke"])
            neg = next(j for j, _ in nb[i] if not rows[j]["smoke"])
            img = Image.open(r["crop"]).convert("RGB")
            t0 = time.perf_counter()
            hint = ref.p_yes([{"type": "image", "image": img},
                              {"type": "text", "text": f"참고: 생김새가 비슷한 다른 사진 {a.k}장 중 {n_smoke}장이 연기였다. " + Q}])
            t1 = time.perf_counter()
            shots = []
            for first, second in ((pos, neg), (neg, pos)):
                say = lambda j: "이 사진에는 연기가 있다." if rows[j]["smoke"] else "이 사진에는 연기가 없다."
                shots.append(ref.p_yes([
                    {"type": "image", "image": Image.open(rows[first]["crop"]).convert("RGB")},
                    {"type": "text", "text": "첫 번째 사진. " + say(first)},
                    {"type": "image", "image": Image.open(rows[second]["crop"]).convert("RGB")},
                    {"type": "text", "text": "두 번째 사진. " + say(second)},
                    {"type": "image", "image": img},
                    {"type": "text", "text": "세 번째 사진. " + Q}]))
            t2 = time.perf_counter()
            rec = {"idx": i, "set": r["set"], "i": r["i"], "j": r["j"], "smoke": r["smoke"], "cls": r["cls"],
                   "positive": r["positive"], "base": r["saved_p_yes"], "knn": n_smoke / a.k,
                   "knn_sim": round(st.mean(s for _, s in top), 4),
                   "pos_sim": round(dict(nb[i])[pos], 4), "neg_sim": round(dict(nb[i])[neg], 4),
                   "hint": round(hint, 4), "shots": round(st.mean(shots), 4),
                   "shots_pos_first": round(shots[0], 4), "shots_neg_first": round(shots[1], 4),
                   "ms_hint": round((t1 - t0) * 1000), "ms_shots": round((t2 - t1) * 500)}
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fo.flush()
            if i % 50 == 0:
                print(i, "/", len(rows), flush=True)
    print("GPU 최대", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GB", flush=True)


def report(out, keep):
    recs = [json.loads(l) for l in open(out, encoding="utf-8")]
    for r in recs:
        r["fuse"] = (r["base"] + r["knn"]) / 2
    methods = ["base", "knn", "hint", "shots", "fuse"]
    print(f"\n{'세트':8}{'방식':7}{'AUC':>7}{'헛탐지 거름':>14}   종류별 거른 수 (연기 탐지 {keep:.0%} 를 남기는 문턱)")
    for s in SETS:
        rs = [r for r in recs if r["set"] == s]
        if not rs:
            continue
        cls = sorted({("연기 사진 속" if r["positive"] else r["cls"]) for r in rs if not r["smoke"]})
        for m in methods:
            pos = sorted(r[m] for r in rs if r["smoke"])
            neg = [r for r in rs if not r["smoke"]]
            t = pos[int(len(pos) * (1 - keep))]
            cell = "  ".join(
                f"{c} {sum(r[m] < t for r in neg if ('연기 사진 속' if r['positive'] else r['cls']) == c)}"
                f"/{sum(('연기 사진 속' if r['positive'] else r['cls']) == c for r in neg)}" for c in cls)
            print(f"{s:8}{m:7}{auc(pos, [r[m] for r in neg]):>7.3f}{sum(r[m] < t for r in neg):>9}/{len(neg):<4}   {cell}")
    print("\n참고 글을 따라간 정도 (hint 와 knn 의 방향이 같은 조각 수)")
    for s in SETS:
        rs = [r for r in recs if r["set"] == s]
        if not rs:
            continue
        same = sum((r["hint"] >= 0.5) == (r["knn"] >= 0.5) for r in rs)
        moved = sum((r["hint"] >= 0.5) != (r["base"] >= 0.5) for r in rs)
        print(f"  {s}: hint 가 knn 과 같은 쪽 {same}/{len(rs)}, base 와 답이 바뀐 조각 {moved}/{len(rs)}")
    print("\nshots 순서 영향 (연기 예시를 먼저 줄 때와 나중에 줄 때 답이 갈린 조각)")
    for s in SETS:
        rs = [r for r in recs if r["set"] == s]
        if rs:
            print(f"  {s}: {sum((r['shots_pos_first'] >= 0.5) != (r['shots_neg_first'] >= 0.5) for r in rs)}/{len(rs)}")
    if recs:
        print(f"\n처리 시간(중앙값): hint {st.median(r['ms_hint'] for r in recs):.0f}ms, "
              f"shots 한 번 {st.median(r['ms_shots'] for r in recs):.0f}ms")


def main():
    ap = argparse.ArgumentParser(description="검증기에 비슷한 참고 조각을 주기 (4.7 ③ 보충)")
    ap.add_argument("--out", default="runs/verify_ref/scores.jsonl")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--keep", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=0, help="조각 수 제한(동작 확인용). 특징은 전부 뽑는다")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    rows = load_dets()
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    print("조각", len(rows), "개", flush=True)
    if not a.report_only:
        if a.limit:
            keep_idx = set(range(0, len(rows), max(1, len(rows) // a.limit)))
            for i, r in enumerate(rows):
                r["_skip"] = i not in keep_idx
        run(a, rows, out)
    report(out, a.keep)


if __name__ == "__main__":
    main()
