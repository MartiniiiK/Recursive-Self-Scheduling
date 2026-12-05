"""Load-test the local chat backend: memory footprint + one real trajectory-diagnosis call.

Run:
    python tools/load_test.py --model /home/kyle/models/Qwen3-4B-Instruct-2507
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024  # KiB -> GiB


def vram_gb() -> tuple[float, float]:
    import torch
    if not torch.cuda.is_available():
        return 0.0, 0.0
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / 1e9, total_b / 1e9


BRIEF = {
    "family": {"members": 3, "n_jobs": 2.0, "n_resources": 6.0,
               "n_transitions": 14.0, "depth_ratio": 0.442, "contention": 0.5},
    "incumbent_weights": {"b_nn": 1.0},
    "routed_workflow": "W_cp",
    "allowed_features": ["t_cp", "t_ops", "t_jobrem", "t_op"],
    "max_edits": 2,
    "findings": [
        {"module": "critical_path", "votes": 3,
         "instances": ["A", "B", "C"],
         "direction": {"t_cp": 1.0},
         "evidence": [{"step": 1, "winner_action": 0, "loser_action": 9,
                       "feature_delta": {"t_cp": 2.0},
                       "module_scores": {"critical_path": 2.0},
                       "makespan_gap": 14.0, "clock_gap": 2.0}]},
    ],
    "recent_ledger": [
        {"round": 0, "module": "critical_path", "workflow": "W_cp",
         "hypothesis": "coherent patch on ['t_cp'] @0.4",
         "parent": 0.0, "child": 0.0, "delta": 0.0,
         "accepted": False, "rejected_by": "holdout degraded 31.00->32.00"},
    ],
}

SYSTEM = (
    "You are the patch writer inside CASCADE, a recursive self-improvement loop for "
    "Petri-net scheduling. You are given contrastive evidence: on the same instance, the "
    "incumbent dispatch program and a weaker program disagree at a specific decision step; "
    "the per-feature score gap is decomposed for you, and the votes say how many distinct "
    "instances agree.\n\nWrite ONE JSON object:\n"
    '{"diagnosis": "...", "module": "critical_path|contention|readiness|flexibility|prior",'
    ' "weights": {feature: value, ...}, "lesson": "one transferable sentence"}'
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    args = ap.parse_args()

    v0, total = vram_gb()
    r0 = rss_gb()
    print(f"[before] VRAM used {v0:.2f} / {total:.2f} GB | peak RSS {r0:.2f} GiB")

    from rsi.backends import HFBackend, strip_thinking
    from rsi.proposer import _extract_json

    backend = HFBackend(args.model)
    t0 = time.time()
    backend.load()
    t_load = time.time() - t0
    v1, _ = vram_gb()
    r1 = rss_gb()
    print(f"[loaded] load {t_load:.1f}s | VRAM used {v1:.2f} GB (+{v1-v0:.2f}) | peak RSS {r1:.2f} GiB (+{r1-r0:.2f})")

    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(BRIEF, ensure_ascii=False)}]
    t0 = time.time()
    raw = backend.chat(messages, max_new_tokens=args.max_new_tokens, temperature=0.2)
    dt = time.time() - t0
    v2, _ = vram_gb()
    r2 = rss_gb()
    print(f"[infer ] {dt:.1f}s | VRAM used {v2:.2f} GB | peak RSS {r2:.2f} GiB")

    obj = _extract_json(raw)
    print(f"[parse ] JSON valid: {obj is not None}")
    clip = (raw or "").strip()
    print("[output]", clip[:700].replace("\n", " ") + ("..." if len(clip) > 700 else ""))
    if isinstance(obj, dict):
        print("[keys  ]", list(obj.keys()))
        print("[weights]", obj.get("weights"))
        print("[lesson ]", obj.get("lesson"))
    print(f"\n[summary] VRAM delta {v2-v0:.2f} GB, peak RSS {r2:.2f} GiB, "
          f"latency {dt:.1f}s for <= {args.max_new_tokens} new tokens")


if __name__ == "__main__":
    main()
