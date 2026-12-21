# ChenFig5_22 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 291
- distinct completed orders: 36
- orders registered / SFT targets kept: 18 (fraction 0.5, keep cap 48)
- pool makespan: best 42.0, median 58.0, kept worst 57.0
- pool seconds: 56.5
- B0 after distillation: 42.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 18, lr 0.0002, batch 4, targets 18, seconds 3.5
- adapter before `1e1aed6c9cd511578c124366` -> after `27da3e47d8b1c65ab5b69ab6`
- per-epoch NLL: epoch 1: nll=0.4408 grad_norm=1.6797 steps=5 | epoch 2: nll=0.3159 grad_norm=1.0625 steps=5 | epoch 3: nll=0.2486 grad_norm=0.9883 steps=5 | epoch 4: nll=0.2078 grad_norm=0.7734 steps=5 | epoch 5: nll=0.1878 grad_norm=0.6523 steps=5

Online result: 96 rounds x 16 proposals, best makespan 37.0, improvement over B0: 5.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
