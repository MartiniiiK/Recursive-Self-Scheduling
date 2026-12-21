# Chen2011Big_33333 — round-zero bootstrap self-distillation

- code commit: `21b22914c5111c0c526eedf62db9f4fdde94afa7`
- simulation pool sampled: 384 (requested 384)
- pool simulations completed: 24
- distinct completed orders: 21
- orders registered / SFT targets kept: 11 (fraction 0.5, keep cap 48)
- pool makespan: best 193.0, median 228.0, kept worst 224.0
- pool seconds: 210.5
- B0 after distillation: 193.0 (draw boot-pool-best)
- init_sha: ``   iqr: 0.05
- SFT: epochs 5, examples 11, lr 0.0002, batch 4, targets 11, seconds 6.1
- adapter before `1e1aed6c9cd511578c124366` -> after `a63aff016558e6eac20e7924`
- per-epoch NLL: epoch 1: nll=0.1439 grad_norm=0.5664 steps=3 | epoch 2: nll=0.0983 grad_norm=0.2734 steps=3 | epoch 3: nll=0.0739 grad_norm=0.2061 steps=3 | epoch 4: nll=0.0634 grad_norm=0.2988 steps=3 | epoch 5: nll=0.0510 grad_norm=0.2734 steps=3

Online result: 96 rounds x 16 proposals, best makespan 96.0, improvement over B0: 97.0

Full machine-readable record: `bootstrap.json` (all pool/selection fields plus every SFT target), `record_config.json`, `result.json`; per-round ledger in `rounds.jsonl`, `live.json`, `proposals.jsonl`; full console output in `terminal.log`.
