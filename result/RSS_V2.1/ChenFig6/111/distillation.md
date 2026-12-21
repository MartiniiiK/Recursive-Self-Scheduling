# ChenFig6_111 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 384
- distinct completed orders: 52
- orders registered / SFT targets kept: 26 (fraction 0.5, keep cap 48)
- pool makespan: best 26.0, median 49.0, kept worst 38.0
- pool seconds: 41.7
- B0 after distillation: 26.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 26, lr 0.0002, batch 4, targets 26, seconds 4.4
- adapter before `1e1aed6c9cd511578c124366` -> after `54a54ecb2ad25b0b152712d8`
- per-epoch NLL: epoch 1: nll=0.5287 grad_norm=1.7500 steps=7 | epoch 2: nll=0.4185 grad_norm=1.4219 steps=7 | epoch 3: nll=0.3492 grad_norm=1.4844 steps=7 | epoch 4: nll=0.3098 grad_norm=2.0469 steps=7 | epoch 5: nll=0.2845 grad_norm=1.1641 steps=7

Online result: 96 rounds x 16 proposals, best makespan 21.0, improvement over B0: 5.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
