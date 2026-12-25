# no_sd (w/o Self-Distillation) ablation - complete 16-task set

Code commit a0e1e1b (RSS-RL V2.1, baseline 21b2291). Protocol: 96 rounds x 16 proposals,
seed 1, bootstrap self-distillation 0 epochs, ablation arm `no_sd`.

- 8 cases run in this batch: ChenFig6_444, Huang2012Fig1RevisedBlocking_1111, Huang2012Fig1RevisedBlocking_2222, Huang2012Fig1RevisedBlocking_3333, Huang2012Fig1RevisedBlocking_4444, Chen2011Big_11112, Chen2011Big_22222, Chen2011Big_33333
- 8 cases imported from branch RSS-V2 `ablation/without self distillation/`
  (run on another server, same commit a0e1e1b and protocol; the imported
  `record_config.json` keeps that server's model path `/root/autodl-tmp/...`):
  ChenFig5_11, ChenFig5_22, ChenFig5_33, ChenFig5_44, ChenFig5_55, ChenFig6_111, ChenFig6_222, ChenFig6_333

Layout: `<instance>/s1/no_sd/` holds the run files. Imported cells map their `raw/`
files there plus `record.sqlite.xz`, `prompts.jsonl.gz`, `proposals.csv`, `rounds.csv`,
`makespan.png` and `checksums.json`. `manifest.json` lists all 16 runs;
`comparison.md`, `run_statistics.csv`, `round_statistics.csv`,
`proposal_statistics.csv`, `phase_statistics.csv`, `macro_statistics.csv`,
`paired_statistics.csv`, `ablation_audit.json` and `figures/` come from
tools/ablation_metrics.py and tools/ablation_plots.py over the merged 16 runs.
