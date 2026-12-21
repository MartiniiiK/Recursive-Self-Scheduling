# ChenFig5_55 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 175
- distinct completed orders: 33
- orders registered / SFT targets kept: 17 (fraction 0.5, keep cap 48)
- pool makespan: best 116.0, median 150.0, kept worst 157.0
- pool seconds: 132.4
- B0 after distillation: 116.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 17, lr 0.0002, batch 4, targets 17, seconds 5.0
- adapter before `1e1aed6c9cd511578c124366` -> after `cd354e48c264ed086da06b8a`
- per-epoch NLL: epoch 1: nll=0.2089 grad_norm=1.3984 steps=5 | epoch 2: nll=0.1156 grad_norm=0.5117 steps=5 | epoch 3: nll=0.0928 grad_norm=0.3672 steps=5 | epoch 4: nll=0.0833 grad_norm=0.3965 steps=5 | epoch 5: nll=0.0742 grad_norm=0.3418 steps=5

Online result: 96 rounds x 16 proposals, best makespan 98.0, improvement over B0: 18.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
