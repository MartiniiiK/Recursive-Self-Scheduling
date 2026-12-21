# ChenFig5_33 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 217
- distinct completed orders: 49
- orders registered / SFT targets kept: 25 (fraction 0.5, keep cap 48)
- pool makespan: best 70.0, median 89.0, kept worst 90.0
- pool seconds: 82.6
- B0 after distillation: 70.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 25, lr 0.0002, batch 4, targets 25, seconds 5.3
- adapter before `1e1aed6c9cd511578c124366` -> after `cef829d7a93c87970e8b1869`
- per-epoch NLL: epoch 1: nll=0.2594 grad_norm=2.0000 steps=7 | epoch 2: nll=0.1936 grad_norm=2.3438 steps=7 | epoch 3: nll=0.1548 grad_norm=0.9297 steps=7 | epoch 4: nll=0.1282 grad_norm=1.0156 steps=7 | epoch 5: nll=0.1254 grad_norm=0.5352 steps=7

Online result: 96 rounds x 16 proposals, best makespan 60.0, improvement over B0: 10.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
