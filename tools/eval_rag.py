"""Does retrieval of structurally similar solved cases close the gap to the KNN baseline?

The prompt is unchanged except that it now carries the 12-number structural summary of this
net and the three nearest solved cases with the delta they earned.  Retrieval is
leave-one-out, so an instance never sees its own entry.
"""
import sys, os, json, argparse
import numpy as np

sys.path.insert(0, "/home/kyle/RSS")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rsi.rollout import Roller
from rsi.prompt_rule import build_messages_v3, signature
from rsi.program import DispatchProgram
from rsi.agent import execute
from tools.train_grpo import parse_rule, feasible_anchors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="runs/grpo/delta_transfer.json")
    ap.add_argument("--instances", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--neighbours", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=1.15)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="runs/grpo/eval_rag.json")
    args = ap.parse_args()

    tab = json.load(open(args.table))["data"]
    names_all = [n for n in tab if tab[n].get("best")]
    V = np.array([tab[n]["vec"] for n in names_all], dtype=float)
    mu, sd = V.mean(0), V.std(0) + 1e-9
    Z = (V - mu) / sd

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    model.eval()

    rows = []
    names = [x for x in args.instances.split(",") if x]
    print(f"{'instance':22s}{'anchor':>8s}{'knn':>7s}{'model@K':>9s}{'feas':>7s}")
    for name in names:
        r = Roller(name)
        fa, fs = feasible_anchors(r)
        anchor = min(fs.values())
        sigv = np.array(signature(r.pf), dtype=float)
        # signature() and struct_vec() share the first twelve entries by construction
        key = np.array(tab[name]["vec"], dtype=float) if name in tab else sigv
        z = (key - mu) / sd
        dist = np.abs(Z - z).sum(1)
        for i, n2 in enumerate(names_all):
            if n2 == name:
                dist[i] = np.inf
        order = np.argsort(dist)[: args.neighbours]
        nbs = []
        for i in order:
            n2 = names_all[i]
            t = tab[n2]
            nbs.append({"sig": " ".join(f"{v:g}" for v in t["vec"]),
                        "anchor": t["best_anchor"], "anchor_ms": t["anchor"],
                        "ms": t["best"],
                        "gain": (t["anchor"] - t["best"]) / t["anchor"] * 100,
                        "delta": t["delta"]})
        msgs = build_messages_v3(r.pf, fa, fs, nbs)
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        enc = tok(text, return_tensors="pt").to("cuda")
        torch.manual_seed(args.seed)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                 temperature=args.temperature, top_p=0.98,
                                 num_return_sequences=args.k, pad_token_id=tok.pad_token_id)
        vals = []
        for i in range(args.k):
            t = tok.decode(out[i][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            w = parse_rule(t)
            if not w:
                vals.append(None)
                continue
            vals.append(execute(r, [], [], DispatchProgram(weights=w, name="x").project())[0])
        ok = [v for v in vals if v is not None]
        knn = tab[name]["best"] if name in tab else None
        rows.append({"instance": name, "anchor": anchor, "knn": knn,
                     "best": min(ok) if ok else None,
                     "feasible": f"{len(ok)}/{len(vals)}", "samples": vals})
        print(f"{name:22s}{anchor:8.0f}{(f'{knn:.0f}' if knn else '-'):>7s}"
              f"{(f'{min(ok):.0f}' if ok else '-'):>9s}{rows[-1]['feasible']:>7s}", flush=True)

    a = np.array([x["anchor"] for x in rows], dtype=float)
    mb = np.array([x["best"] if x["best"] is not None else 1e9 for x in rows], dtype=float)
    kb = np.array([x["knn"] if x["knn"] is not None else 1e9 for x in rows], dtype=float)
    print(f"\nmean improvement over the anchor:  model@K "
          f"{(a - np.minimum(mb, a)).mean() / a.mean() * 100 if False else np.mean((a - np.minimum(mb, a)) / a * 100):+.2f}%"
          f"   knn {np.mean((a - np.minimum(kb, a)) / a * 100):+.2f}%")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rows, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
