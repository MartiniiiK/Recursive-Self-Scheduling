# Huang2012Fig1RevisedBlocking_2222 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 374
- distinct completed orders: 183
- orders registered / SFT targets kept: 48 (fraction 0.5, keep cap 48)
- pool makespan: best 1073.0, median 1844.0, kept worst 1651.0
- pool seconds: 151.6
- B0 after distillation: 1073.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 48, lr 0.0002, batch 4, targets 48, seconds 14.6
- adapter before `1e1aed6c9cd511578c124366` -> after `81d5f878e2f02f320b7df7c4`
- per-epoch NLL: epoch 1: nll=0.4021 grad_norm=0.8789 steps=12 | epoch 2: nll=0.3167 grad_norm=0.4746 steps=12 | epoch 3: nll=0.2535 grad_norm=0.7500 steps=12 | epoch 4: nll=0.2065 grad_norm=0.6797 steps=12 | epoch 5: nll=0.1885 grad_norm=0.5273 steps=12

Online result: 96 rounds x 16 proposals, best makespan 796.0, improvement over B0: 277.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
