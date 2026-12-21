# Chen2011Big_11112 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 384
- distinct completed orders: 152
- orders registered / SFT targets kept: 48 (fraction 0.5, keep cap 48)
- pool makespan: best 77.0, median 99.0, kept worst 92.0
- pool seconds: 100.3
- B0 after distillation: 77.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 48, lr 0.0002, batch 4, targets 48, seconds 10.8
- adapter before `1e1aed6c9cd511578c124366` -> after `ff8dec4c125846b25ca0a14a`
- per-epoch NLL: epoch 1: nll=0.3699 grad_norm=0.6055 steps=12 | epoch 2: nll=0.2899 grad_norm=0.5273 steps=12 | epoch 3: nll=0.2543 grad_norm=1.1250 steps=12 | epoch 4: nll=0.2215 grad_norm=0.5586 steps=12 | epoch 5: nll=0.1953 grad_norm=0.6094 steps=12

Online result: 96 rounds x 16 proposals, best makespan 39.0, improvement over B0: 38.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
