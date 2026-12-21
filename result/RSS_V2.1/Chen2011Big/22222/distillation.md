# Chen2011Big_22222 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 341
- distinct completed orders: 263
- orders registered / SFT targets kept: 48 (fraction 0.5, keep cap 48)
- pool makespan: best 114.0, median 149.0, kept worst 139.0
- pool seconds: 170.4
- B0 after distillation: 114.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 48, lr 0.0002, batch 4, targets 48, seconds 16.4
- adapter before `1e1aed6c9cd511578c124366` -> after `0045a4de466d9e3063c08253`
- per-epoch NLL: epoch 1: nll=0.2563 grad_norm=0.4551 steps=12 | epoch 2: nll=0.2078 grad_norm=0.3867 steps=12 | epoch 3: nll=0.1666 grad_norm=0.3496 steps=12 | epoch 4: nll=0.1443 grad_norm=0.4277 steps=12 | epoch 5: nll=0.1219 grad_norm=0.3555 steps=12

Online result: 96 rounds x 16 proposals, best makespan 52.0, improvement over B0: 62.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
