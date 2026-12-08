"""Exercise the production one-token policy selector with local pretrained Qwen weights."""
import argparse
from collections import Counter
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rss
import torch
from rss.evolve.plan_experience import (
    chosen_rule,
    clause_text,
    planning_examples,
    proposal_instruction,
    proposal_menu,
    select_programs,
)
from rss.policy.llm import StepLoRAPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("ledger", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with sqlite3.connect(args.ledger.resolve().as_uri() + "?mode=ro", uri=True) as con:
        cards = planning_examples(con, 10 ** 9)
    if not cards:
        raise ValueError("ledger has no verified planning contrasts")
    policy = StepLoRAPolicy(args.model, device=args.device)
    if args.device == "cpu":
        # Many workstation CPUs emulate BF16 matmul. Keep the same pretrained
        # parameters and logit mask while using the native CPU compute type.
        policy.model.float()
    torch.manual_seed(1)
    menus = [proposal_menu(card) for card in cards]
    prompts = [
        policy.encode_intent_prompt([{"role": "system", "content": "You construct schedules on a timed Petri net."},
                                     {"role": "user", "content": proposal_instruction(card)}])
        for card in cards
    ]
    with policy.base_text_mode():
        indices = select_programs(policy, prompts, menus, 0.9, 2)
    results = Counter()
    for card, menu, idx in zip(cards, menus, indices):
        verdict, rule = chosen_rule(idx, card, "qwen-test")
        assert (menu[idx] is None and verdict == "pass" and rule is None) or (
            menu[idx] is not None and verdict == "supported" and rule
        )
        print(f"{idx+1}/{len(menu)} {clause_text(menu[idx])}")
        results[verdict] += 1
    print(policy.model.config.model_type, results)


if __name__ == "__main__":
    main()
