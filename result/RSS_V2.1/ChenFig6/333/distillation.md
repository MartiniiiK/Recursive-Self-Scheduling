# ChenFig6_333 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 169
- distinct completed orders: 81
- orders registered / SFT targets kept: 41 (fraction 0.5, keep cap 48)
- pool makespan: best 85.0, median 134.0, kept worst 129.0
- pool seconds: 113.1
- B0 after distillation: 85.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 41, lr 0.0002, batch 4, targets 41, seconds 9.9
- adapter before `1e1aed6c9cd511578c124366` -> after `248f2d5409e8841f8a1e460e`
- per-epoch NLL: epoch 1: nll=0.2386 grad_norm=0.7148 steps=11 | epoch 2: nll=0.2336 grad_norm=0.4902 steps=11 | epoch 3: nll=0.1796 grad_norm=0.4980 steps=11 | epoch 4: nll=0.1521 grad_norm=0.4004 steps=11 | epoch 5: nll=0.1239 grad_norm=0.4043 steps=11

Online result: 96 rounds x 16 proposals, best makespan 50.0, improvement over B0: 35.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
