# ChenFig5_11 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 378
- distinct completed orders: 13
- orders registered / SFT targets kept: 7 (fraction 0.5, keep cap 48)
- pool makespan: best 26.0, median 29.0, kept worst 30.0
- pool seconds: 29.8
- B0 after distillation: 26.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 7, lr 0.0002, batch 4, targets 7, seconds 1.3
- adapter before `1e1aed6c9cd511578c124366` -> after `f8c9fe6ff70a95ecc5ce4b90`
- per-epoch NLL: epoch 1: nll=0.4268 grad_norm=2.2188 steps=2 | epoch 2: nll=0.3132 grad_norm=1.7656 steps=2 | epoch 3: nll=0.2332 grad_norm=1.0000 steps=2 | epoch 4: nll=0.2045 grad_norm=0.7266 steps=2 | epoch 5: nll=0.2001 grad_norm=0.8867 steps=2

Online result: 96 rounds x 16 proposals, best makespan 21.0, improvement over B0: 5.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
