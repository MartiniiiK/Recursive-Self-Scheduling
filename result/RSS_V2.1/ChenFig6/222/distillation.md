# ChenFig6_222 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 337
- distinct completed orders: 82
- orders registered / SFT targets kept: 41 (fraction 0.5, keep cap 48)
- pool makespan: best 59.0, median 92.0, kept worst 82.0
- pool seconds: 78.8
- B0 after distillation: 59.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 41, lr 0.0002, batch 4, targets 41, seconds 8.3
- adapter before `1e1aed6c9cd511578c124366` -> after `dab6c159281a906fc523958d`
- per-epoch NLL: epoch 1: nll=0.3419 grad_norm=0.8008 steps=11 | epoch 2: nll=0.2663 grad_norm=0.4707 steps=11 | epoch 3: nll=0.2437 grad_norm=0.4453 steps=11 | epoch 4: nll=0.1954 grad_norm=0.3809 steps=11 | epoch 5: nll=0.1663 grad_norm=0.3691 steps=11

Online result: 96 rounds x 16 proposals, best makespan 38.0, improvement over B0: 21.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
