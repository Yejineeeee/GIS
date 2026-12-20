# -*- coding: utf-8 -*-
"""후보 밑동을 둘씩 놓고 VLM 에게 어느 쪽이 더 맞는지 묻는다 (WBS 4.7 ① 보충).

4.7 ① 에서 번호 고르기(여러 후보 중 하나)와 후보마다 예/아니오(절대 판정)는 신호가
없었다(docs/vlm_base_pick.md). 학습 없는 VLM 은 절대 점수는 못 믿어도 둘을 견주는 것은
할 수 있다는 보고가 있어(교차 시점 위치 추정 재순위, arXiv 2603.27251) 묻는 방식만
바꿔 다시 본다. 후보와 정답 거리는 tools/pick_base.py 결과를 그대로 읽는다.

    python tools/vlm_pick_pair.py
    python tools/vlm_pick_pair.py --views mark crop --report-only

보는 화면 두 가지
    mark  사진 전체에 십자 A, B 두 개만 그린다. "더 가까운 십자는 A 인가 B 인가"
    crop  후보 둘레를 각각 잘라 사진 두 장으로 준다. "1 인가 2 인가"
쌍마다 두 번 묻는다(어느 후보를 A/1 로 둘지 바꿔서). 첫 토큰 확률만 읽고, 두 순서를
평균해 표시 순서 선호를 뺀다.

보는 것
    - 쌍 단위: 정답에 더 가까운 후보를 고른 비율. 거리 차가 큰 쌍(30m 이상)만 따로
    - 표시 순서 선호: 한 번 물었을 때 앞 표시(A, 1)를 고른 비율
    - 사진 단위: 쌍 승률이 가장 높은 후보를 골랐을 때 위치 오차. 지금 방식(conf 최고),
      후보 중 최선과 나란히
"""
import argparse
import itertools
import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))

YELLOW, BLACK = (255, 230, 0), (0, 0, 0)
PROMPT_MARK = ("사진에 노란 십자 A 와 B 가 있다. 연기가 땅에서 피어오르기 시작하는 자리에 "
               "더 가까운 십자는 어느 쪽인가. A 또는 B 로만 답하라.")
PROMPT_CROP = ("두 사진은 같은 장면의 서로 다른 곳을 확대한 것이고, 가운데에 노란 십자가 있다. "
               "십자 자리가 연기가 땅에서 피어오르기 시작하는 곳에 더 가까운 사진은 "
               "첫 번째인가 두 번째인가. 1 또는 2 로만 답하라.")
# 한국어 질문 탓인지 보려고 같은 질문을 영어로도 둔다 (--views mark_en crop_en)
PROMPT_MARK_EN = ("There are two yellow crosses in the photo, A and B. Which cross is closer to the spot "
                  "where the smoke starts rising from the ground? Answer only A or B.")
PROMPT_CROP_EN = ("The two photos are close-ups of different spots in the same scene, each with a yellow cross "
                  "at the center. In which photo is the cross closer to the spot where the smoke starts rising "
                  "from the ground, the first or the second? Answer only 1 or 2.")
# 낱말 탓인지 보려고 표현만 바꾼 질문 (--views mark_origin mark_start mark_source_en)
PROMPT_MARK_ORIGIN = ("사진에 노란 십자 A 와 B 가 있다. 발화 지점에 더 가까운 십자는 어느 쪽인가. "
                      "A 또는 B 로만 답하라.")
PROMPT_MARK_START = ("사진에 노란 십자 A 와 B 가 있다. 연기 발생 시작 지점에 더 가까운 십자는 어느 쪽인가. "
                     "A 또는 B 로만 답하라.")
PROMPT_MARK_SOURCE_EN = ("There are two yellow crosses in the photo, A and B. Which cross is closer to the source "
                         "of the smoke (the point of ignition)? Answer only A or B.")
PROMPTS = {"mark": PROMPT_MARK, "crop": PROMPT_CROP, "mark_en": PROMPT_MARK_EN, "crop_en": PROMPT_CROP_EN,
           "mark_origin": PROMPT_MARK_ORIGIN, "mark_start": PROMPT_MARK_START,
           "mark_source_en": PROMPT_MARK_SOURCE_EN}
CROP_SIDE, CROP_OUT = 320, 448


def draw_cross(d, x, y, label=None, size=18, font=None):
    for w, col in ((7, BLACK), (3, YELLOW)):
        d.line([(x - size, y), (x + size, y)], fill=col, width=w)
        d.line([(x, y - size), (x, y + size)], fill=col, width=w)
    if label:
        tx, ty = x + size + 4, y - size - 30
        d.rectangle([tx - 3, ty - 2, tx + 26, ty + 32], fill=BLACK)
        d.text((tx, ty), label, fill=YELLOW, font=font)


def mark_image(img, a, b, font):
    from PIL import ImageDraw
    im = img.copy()
    d = ImageDraw.Draw(im)
    draw_cross(d, a["x"], a["y"], "A", font=font)
    draw_cross(d, b["x"], b["y"], "B", font=font)
    return im


def crop_image(img, c):
    from PIL import Image, ImageDraw
    W, H = img.size
    half = CROP_SIDE // 2
    box = (int(c["x"] - half), int(c["y"] - half), int(c["x"] + half), int(c["y"] + half))
    cv = Image.new("RGB", (CROP_SIDE, CROP_SIDE), (128, 128, 128))
    cv.paste(img.crop((max(box[0], 0), max(box[1], 0), min(box[2], W), min(box[3], H))),
             (max(-box[0], 0), max(-box[1], 0)))
    cv = cv.resize((CROP_OUT, CROP_OUT), Image.LANCZOS)
    draw_cross(ImageDraw.Draw(cv), CROP_OUT // 2, CROP_OUT // 2, size=14)
    return cv


class Pair:
    def __init__(self):
        import torch
        from vlm_pick import Picker
        self.torch = torch
        self.p = Picker()
        tok = self.p.processor.tokenizer
        first = lambda s: tok.encode(s, add_special_tokens=False)[0]
        ab, n12 = (first("A"), first("B")), (first("1"), first("2"))
        self.ids = {v: (ab if v.startswith("mark") else n12) for v in PROMPTS}

    def ask(self, view, images, text):
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
        self.p.processor.image_processor.max_pixels = (768 * 768) if view.startswith("mark") else (CROP_OUT * CROP_OUT)
        inp = self.p.processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(self.p.model.device)
        with self.torch.inference_mode():
            pr = self.torch.softmax(self.p.model(**inp).logits[0, -1].float(), -1)
        a, b = (float(pr[t]) for t in self.ids[view])
        return a / (a + b + 1e-12), a + b


def run(a, frames, out):
    from PIL import Image, ImageFont
    try:
        font = ImageFont.truetype("arialbd.ttf", 30)
    except OSError:
        font = ImageFont.load_default()
    done = set()
    if out.is_file():
        done = {(r["view"], r["image"], r["i"], r["j"], r["first"]) for r in map(json.loads, open(out, encoding="utf-8"))}
    pr = Pair()
    with open(out, "a", encoding="utf-8") as fo:
        for fr in frames:
            img = Image.open(Path(a.frames) / fr["image"]).convert("RGB")
            cs = fr["candidates"]
            for i, j in itertools.combinations(range(len(cs)), 2):
                if abs(cs[i]["err_m"] - cs[j]["err_m"]) < a.min_gap:
                    continue
                for view in a.views:
                    for first in (i, j):                       # first: A 또는 1 자리에 둔 후보
                        if (view, fr["image"], i, j, first) in done:
                            continue
                        x, y = (cs[i], cs[j]) if first == i else (cs[j], cs[i])
                        t0 = time.perf_counter()
                        if view.startswith("mark"):
                            p, mass = pr.ask(view, [mark_image(img, x, y, font)], PROMPTS[view])
                        else:
                            p, mass = pr.ask(view, [crop_image(img, x), crop_image(img, y)], PROMPTS[view])
                        fo.write(json.dumps({
                            "view": view, "image": fr["image"], "i": i, "j": j, "first": first,
                            "p_first": round(p, 4), "mass": round(mass, 4),
                            "err_i": cs[i]["err_m"], "err_j": cs[j]["err_m"],
                            "ms": round((time.perf_counter() - t0) * 1000)}, ensure_ascii=False) + "\n")
                        fo.flush()
            print(fr["image"], len(cs), flush=True)


def report(frames, out, gap):
    recs = [json.loads(l) for l in open(out, encoding="utf-8")]
    by_img = {f["image"]: f for f in frames}
    for view in sorted({r["view"] for r in recs}):
        rs = [r for r in recs if r["view"] == view]
        pairs = {}
        for r in rs:
            # p_i: 후보 i 를 고른 확률. 두 순서를 평균한다
            p_i = r["p_first"] if r["first"] == r["i"] else 1 - r["p_first"]
            pairs.setdefault((r["image"], r["i"], r["j"]), []).append((p_i, r))
        full = {k: v for k, v in pairs.items() if len(v) == 2}
        print(f"\n[{view}] 쌍 {len(full)}개, 물음 {len(rs)}번, 답 확률합 평균 {st.mean(r['mass'] for r in rs):.2f}, "
              f"한 번 {st.median(r['ms'] for r in rs):.0f}ms")
        print(f"  앞 표시(A, 1)를 고른 비율: {sum(r['p_first'] > 0.5 for r in rs)}/{len(rs)}")
        flip = sum((v[0][0] > 0.5) != (v[1][0] > 0.5) for v in full.values())
        print(f"  순서를 바꾸면 고른 후보가 바뀐 쌍: {flip}/{len(full)}")
        for name, sel in (("모든 쌍", lambda d: d > 0), (f"거리 차 {gap}m 이상", lambda d: d >= gap)):
            ok = n = 0
            for (im, i, j), v in full.items():
                r = v[0][1]
                d = abs(r["err_i"] - r["err_j"])
                if not sel(d):
                    continue
                p_i = (v[0][0] + v[1][0]) / 2
                n += 1
                ok += (p_i > 0.5) == (r["err_i"] < r["err_j"])
            print(f"  {name}: 더 가까운 후보를 고름 {ok}/{n}" + (f" ({ok / n:.0%})" if n else ""))
        # 사진 단위: 쌍 승률 평균이 가장 높은 후보
        errs = {"지금(conf 최고)": [], "둘씩 비교": [], "후보 중 최선": [], "아무렇게나(평균)": []}
        for im, f in by_img.items():
            cs = f["candidates"]
            if len(cs) < 2:
                continue
            win = [[] for _ in cs]
            for (im2, i, j), v in full.items():
                if im2 != im:
                    continue
                p_i = (v[0][0] + v[1][0]) / 2
                win[i].append(p_i)
                win[j].append(1 - p_i)
            if not all(win):
                continue
            pick = max(range(len(cs)), key=lambda k: st.mean(win[k]))
            errs["지금(conf 최고)"].append(f["now_err_m"])
            errs["둘씩 비교"].append(cs[pick]["err_m"])
            errs["후보 중 최선"].append(min(c["err_m"] for c in cs))
            errs["아무렇게나(평균)"].append(st.mean(c["err_m"] for c in cs))
        print(f"  사진 {len(errs['둘씩 비교'])}장 (후보 2개 이상)")
        for k, v in errs.items():
            if v:
                print(f"    {k:14} 평균 {st.mean(v):6.1f}m  중앙값 {st.median(v):6.1f}m  100m 넘음 {sum(e > 100 for e in v)}장")
        best = sum(a == b for a, b in zip(errs["둘씩 비교"], errs["후보 중 최선"]))
        print(f"    둘씩 비교가 후보 중 최선을 고른 사진: {best}/{len(errs['둘씩 비교'])}")


def main():
    ap = argparse.ArgumentParser(description="후보 밑동 둘씩 비교 (4.7 ① 보충)")
    ap.add_argument("--cands", default="runs/pick_all/candidates.jsonl")
    ap.add_argument("--frames", default="sim/frames")
    ap.add_argument("--out", default="runs/pick_pair/pairs.jsonl")
    ap.add_argument("--views", nargs="+", default=["mark", "crop"])
    ap.add_argument("--gap", type=float, default=30.0)
    ap.add_argument("--min-gap", type=float, default=0.0, help="두 후보의 거리 차가 이보다 작은 쌍은 묻지 않는다")
    ap.add_argument("--limit", type=int, default=0, help="사진 수 제한(동작 확인용)")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    frames = [json.loads(l) for l in open(ROOT / a.cands, encoding="utf-8")]
    if a.limit:
        frames = frames[: a.limit]
    a.frames = str(ROOT / a.frames)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    n = sum(len(f["candidates"]) * (len(f["candidates"]) - 1) // 2 for f in frames)
    print("사진", len(frames), "장, 쌍", n, "개", flush=True)
    if not a.report_only:
        run(a, frames, out)
    report(frames, out, a.gap)


if __name__ == "__main__":
    main()
