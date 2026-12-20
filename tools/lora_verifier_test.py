# -*- coding: utf-8 -*-
"""학습이 끝난 LoRA 검증기(A, B)를 시험한다. 시험은 한 번만 하므로 결과가 있으면 다시 재지 않는다.

    python tools/lora_verifier_test.py score --net base   # 지금 검증기(LoRA 없음)로 저장된 값이 재현되는지
    python tools/lora_verifier_test.py score --net A
    python tools/lora_verifier_test.py score --net B
    python tools/lora_verifier_test.py report

저장본은 val.jsonl 의 AI Hub 검증 AUC 가 가장 높은 것(같으면 먼저 나온 것). 문턱은 지금 검증기 0.7, LoRA 0.5.
"""
import argparse
import collections
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))
from hardneg_probe import TESTS, summarize, test_rows  # noqa: E402
from lora_verifier import OUT, read, write  # noqa: E402

TAU = {"base": 0.7, "A": 0.5, "B": 0.5}
D = OUT / "test"


def sets():
    out = {}
    for nm in ("eval", "mix150"):
        crops = ROOT / TESTS[nm][1]
        out[nm] = [dict(r, png=str(crops / f"{r['id']}.png")) for r in test_rows(nm)]
    out["newplace"] = read(OUT / "newplace.jsonl")
    return out


def best(s):
    rows = read(OUT / f"set_{s}" / "val.jsonl")
    return max(rows, key=lambda r: r["aihub"]["auc"])["step"]      # 같으면 먼저 나온 것


def cmd_score(a):
    import torch
    from lora_verifier_train import Net
    D.mkdir(exist_ok=True)
    f = D / f"score_{a.net}.jsonl"
    if f.exists():
        raise SystemExit(f"이미 시험했다: {f}")
    net = Net(lora=a.net != "base")
    if a.net != "base":
        ck = OUT / f"set_{a.net}" / f"lora_{best(a.net):05d}.pt"
        print("저장본", ck.name, flush=True)
        net.load(torch.load(ck, map_location="cpu", weights_only=True))
    rows = []
    for nm, rs in sets().items():
        for r, p in zip(rs, net.score(rs)):
            rows.append({"set": nm, "id": r["id"], "kind": r["kind"], "smoke": r["smoke"], "p": p, "p_old": r.get("p_old")})
        print(nm, len(rs), flush=True)
    write(f, rows)


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def cmd_report(a):
    S = {n: read(D / f"score_{n}.jsonl") for n in TAU if (D / f"score_{n}.jsonl").exists()}
    rep = {"저장본": {n: best(n) for n in S if n != "base"}}
    for nm in ("eval", "mix150", "newplace"):
        for n, rows in S.items():
            rs = [r for r in rows if r["set"] == nm]
            q = [r["p"] for r in rs]
            if nm != "newplace":
                rep[f"{nm} {n}"] = summarize(rs, q, TAU[n])
            else:
                c = collections.defaultdict(lambda: [0, 0])
                for r in rs:
                    c[r["kind"]][0] += r["p"] < TAU[n]
                    c[r["kind"]][1] += 1
                rep[f"{nm} {n}"] = {k: f"{x}/{y}" for k, (x, y) in sorted(c.items())}
            if n == "base" and nm != "newplace":
                rep[f"{nm} 저장된 값"] = summarize(rs, [r["p_old"] for r in rs], 0.7)
                rep[f"{nm} 재현 차이(최대)"] = round(max(abs(r["p"] - r["p_old"]) for r in rs), 4)
            elif n != "base" and "base" in S:
                bs = {r["id"]: r for r in S["base"] if r["set"] == nm}
                for lab, want in (("연기 남김", True), ("헛탐지 거름", False)):
                    x = [((bs[r["id"]]["p"] >= TAU["base"]) == want, (r["p"] >= TAU[n]) == want)
                         for r in rs if r["smoke"] == want]
                    up, dn = sum(v and not u for u, v in x), sum(u and not v for u, v in x)
                    if x:
                        rep[f"{nm} {n} {lab} 바뀐 것"] = {"맞게": up, "틀리게": dn, "p": round(mcnemar(up, dn), 3)}
    for k, v in rep.items():
        print(k, json.dumps(v, ensure_ascii=False))
    json.dump(rep, open(D / "report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score")
    p.add_argument("--net", choices=list(TAU), required=True)
    sub.add_parser("report")
    a = ap.parse_args()
    {"score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
