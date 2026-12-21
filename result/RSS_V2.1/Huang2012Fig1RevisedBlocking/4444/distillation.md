# Huang2012Fig1RevisedBlocking_4444 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 98
- distinct completed orders: 83
- orders registered / SFT targets kept: 42 (fraction 0.5, keep cap 48)
- pool makespan: best 2207.0, median 2675.5, kept worst 2669.0
- pool seconds: 272.1
- B0 after distillation: 2207.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 42, lr 0.0002, batch 4, targets 42, seconds 25.7
- adapter before `1e1aed6c9cd511578c124366` -> after `fc3d44a2851a335cf6b52fbb`
- per-epoch NLL: epoch 1: nll=0.1750 grad_norm=0.4863 steps=11 | epoch 2: nll=0.1360 grad_norm=0.2734 steps=11 | epoch 3: nll=0.1055 grad_norm=0.2432 steps=11 | epoch 4: nll=0.0888 grad_norm=0.3457 steps=11 | epoch 5: nll=0.0764 grad_norm=0.1729 steps=11

Online result: 96 rounds x 16 proposals, best makespan 1874.0, improvement over B0: 333.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
