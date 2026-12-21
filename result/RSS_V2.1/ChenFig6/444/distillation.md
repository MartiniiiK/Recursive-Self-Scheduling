# ChenFig6_444 — round-zero bootstrap self-distillation (imported run)

This cell is NOT a new RSS_V2.1 run. It is the finished run `RSS_21b2291_ChenFig6_444_96r_s1` (same code commit 21b2291, 96 rounds, 16 slots, seed 1), placed here by instruction. Its bootstrap self-distillation used **3 epochs** (the other RSS_V2.1 cells use 5).

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 125
- distinct completed orders: 65
- SFT targets kept: 33 (fraction 0.5, keep cap 48)
- pool makespan: best 123.0, median 172.0, kept worst 169.0
- pool seconds: 146.3
- B0 after distillation: 123.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 3, examples 33, lr 0.0002, batch 4, targets 33, seconds 6.3
- adapter before `1e1aed6c9cd511578c124366` -> after `2221d910b67117c275ba36bc`
- per-epoch NLL: epoch 1: nll=0.2687 grad_norm=1.4688 steps=9 | epoch 2: nll=0.2026 grad_norm=0.8672 steps=9 | epoch 3: nll=0.1581 grad_norm=0.6836 steps=9

Online result: 96 rounds x 16 proposals, best makespan 70.0, improvement over B0: 53.0

Full machine-readable record: `bootstrap.json`, `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; console output in `terminal.log`.
