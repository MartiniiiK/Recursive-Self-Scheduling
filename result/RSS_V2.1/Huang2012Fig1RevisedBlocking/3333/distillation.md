# Huang2012Fig1RevisedBlocking_3333 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 331
- distinct completed orders: 252
- orders registered / SFT targets kept: 48 (fraction 0.5, keep cap 48)
- pool makespan: best 1550.0, median 2495.0, kept worst 2286.0
- pool seconds: 227.9
- B0 after distillation: 1550.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 48, lr 0.0002, batch 4, targets 48, seconds 21.5
- adapter before `1e1aed6c9cd511578c124366` -> after `5426ae58c2eca71e56fc2bcb`
- per-epoch NLL: epoch 1: nll=0.2530 grad_norm=0.5625 steps=12 | epoch 2: nll=0.1918 grad_norm=0.4707 steps=12 | epoch 3: nll=0.1474 grad_norm=0.4121 steps=12 | epoch 4: nll=0.1280 grad_norm=1.5859 steps=12 | epoch 5: nll=0.1209 grad_norm=0.7266 steps=12

Online result: 96 rounds x 16 proposals, best makespan 1383.0, improvement over B0: 167.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
