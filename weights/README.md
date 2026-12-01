# Model weights

Two artefacts are needed for a full run. **Neither is stored in this repository** — together
they are several gigabytes, and Git is the wrong transport for them.

```
weights/
├── base/         Qwen3-4B-Instruct-2507 snapshot   (~8 GB)
├── sft/
│   └── adapter.pt  the LoRA adapter RSS starts from (~66 MB)
└── README.md     this file
```

## 1. Base model — `weights/base/`

A standard Hugging Face snapshot directory:

```
weights/base/
├── config.json
├── generation_config.json
├── tokenizer.json
├── tokenizer_config.json
├── model-00001-of-00002.safetensors
└── model-00002-of-00002.safetensors
```

Either download it yourself (mirror in brackets, if `huggingface.co` is slow):

```bash
# official
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir weights/base

# or with the hf mirror configured globally
git clone https://hf-mirror.com/Qwen/Qwen3-4B-Instruct-2507 weights/base
```

or point the code at a hub id directly:

```bash
export RSS_MODEL=Qwen/Qwen3-4B-Instruct-2507
```

The code reads `RSS_MODEL` first, then `PNSPIRAL_MODEL`, then falls back to the hub id, so no
file edit is needed.

## 2. Adapter — `weights/sft/adapter.pt`

The LoRA delta that the shipped runs started from: rank 16, alpha 32, 252 adapted modules,
optimiser state not included.

| | |
|---|---|
| file | `weights/sft/adapter.pt` |
| size | 66 186 007 bytes |
| sha256 | `2c25be30bf981e746888c6227688cc702d7231e02493a31f7c617ed60982ea82` |
| produced by | schedule self-distillation on `Chen2011Big_11112`: 384 sampled plans, 384 verified, best 40, median 59, best 48 kept as distillation targets |
| recorded in | `results/Chen2011Big_11112/*/bootstrap.json` under `init_sha` |

Verify a copy before using it:

```bash
sha256sum weights/sft/adapter.pt
# 2c25be30bf981e746888c6227688cc702d7231e02493a31f7c617ed60982ea82
```

Contact the maintainers for the file. Once it is in place, nothing else needs configuring.

## 3. Starting without an adapter

If you omit `--init-ckpt` (or pass a path that does not exist), `tools/run_rss.py` starts from
the base model with a **zero-initialised** LoRA delta:

```bash
python tools/run_rss.py --instance Chen2011Big_11112 --init-ckpt "" --out runs/scratch
```

What this means precisely:

* the policy is the base instruct model, so round-zero proposals are the base model's
  schedules, not the distilled ones;
* the frozen anchor is that same base configuration, so the KL term measures drift away from
  the base instruct model;
* the loop still needs its round-zero archive: it samples `--bootstrap-pool 384` plans,
  verifies them, keeps the best `--bootstrap-keep 48`, and registers the best verified one as
  `B0`.

This is the honest "train from zero" path in this repository: no weight of ours is loaded, and
every number the run reports is produced from the base model onwards.

## 4. Why nothing is written back

Every run is configured with `save_adapters="never"`, and the runner refuses any other value.
There is no resume, no rolling checkpoint and no "best adapter" file. Consequence: the
experiment is a pure function of (base model, starting adapter, seed, configuration), the
output directory stays small, and a report can never be attributed to a weight file other than
the one recorded in `bootstrap.json`.

If you need the trained adapter of a run for a follow-up experiment, the loop's training data
(`draw`, `proposal_decision`, `block` tables) is archived in `record.sqlite.gz`, and the update
is deterministic given the block — so it can be reproduced exactly, at the cost of the compute.
