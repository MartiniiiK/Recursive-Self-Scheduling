# ChenFig5_44 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 178
- distinct completed orders: 40
- orders registered / SFT targets kept: 20 (fraction 0.5, keep cap 48)
- pool makespan: best 92.0, median 118.0, kept worst 123.0
- pool seconds: 107.5
- B0 after distillation: 92.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 20, lr 0.0002, batch 4, targets 20, seconds 4.5
- adapter before `1e1aed6c9cd511578c124366` -> after `734f5389c7b5eebd50eae2ef`
- per-epoch NLL: epoch 1: nll=0.2315 grad_norm=0.9727 steps=5 | epoch 2: nll=0.1547 grad_norm=0.6445 steps=5 | epoch 3: nll=0.1268 grad_norm=0.4473 steps=5 | epoch 4: nll=0.1038 grad_norm=0.4375 steps=5 | epoch 5: nll=0.0875 grad_norm=0.4258 steps=5

Online result: 96 rounds x 16 proposals, best makespan 77.0, improvement over B0: 15.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
