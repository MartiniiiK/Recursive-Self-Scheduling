# RSS 配对消融

最终工期包含启动排程。相对变化为正表示变体工期更长。胜平负从变体角度统计。
未解 0 项，缺组 80 项，核验错误 0 项，警告 0 项。未通过核验的配对不参与比较。覆盖数见 macro_statistics.csv。

| 方法 | 实例数 | 配对数 | ΔC (%) | Anytime Gap (%) | 完工率 (%) | 胜/平/负 |
|---|---:|---:|---:|---:|---:|---:|
| w/o Self-Distillation | 16 | 0 | — | — | 77.32 | 0/0/0 |

## 最终交付工期

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | 37 | — | — | — | — |
| Chen2011Big_22222 | 1 | — | 73 | — | — | — | — |
| Chen2011Big_33333 | 1 | — | 102 | — | — | — | — |
| ChenFig5_11 | 1 | — | 21 | — | — | — | — |
| ChenFig5_22 | 1 | — | 35 | — | — | — | — |
| ChenFig5_33 | 1 | — | 57 | — | — | — | — |
| ChenFig5_44 | 1 | — | 85 | — | — | — | — |
| ChenFig5_55 | 1 | — | 99 | — | — | — | — |
| ChenFig6_111 | 1 | — | 21 | — | — | — | — |
| ChenFig6_222 | 1 | — | 35 | — | — | — | — |
| ChenFig6_333 | 1 | — | 54 | — | — | — | — |
| ChenFig6_444 | 1 | — | 74 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | 425 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | 882 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | 1345 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | 1846 | — | — | — | — |

## 在线最优工期

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | 37 | — | — | — | — |
| Chen2011Big_22222 | 1 | — | 73 | — | — | — | — |
| Chen2011Big_33333 | 1 | — | 102 | — | — | — | — |
| ChenFig5_11 | 1 | — | 21 | — | — | — | — |
| ChenFig5_22 | 1 | — | 35 | — | — | — | — |
| ChenFig5_33 | 1 | — | 57 | — | — | — | — |
| ChenFig5_44 | 1 | — | 85 | — | — | — | — |
| ChenFig5_55 | 1 | — | 99 | — | — | — | — |
| ChenFig6_111 | 1 | — | 21 | — | — | — | — |
| ChenFig6_222 | 1 | — | 35 | — | — | — | — |
| ChenFig6_333 | 1 | — | 54 | — | — | — | — |
| ChenFig6_444 | 1 | — | 74 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | 425 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | 882 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | 1345 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | 1846 | — | — | — | — |

## 首次达到最终工期的轮次

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | 85 | — | — | — | — |
| Chen2011Big_22222 | 1 | — | 53 | — | — | — | — |
| Chen2011Big_33333 | 1 | — | 80 | — | — | — | — |
| ChenFig5_11 | 1 | — | 23 | — | — | — | — |
| ChenFig5_22 | 1 | — | 49 | — | — | — | — |
| ChenFig5_33 | 1 | — | 46 | — | — | — | — |
| ChenFig5_44 | 1 | — | 86 | — | — | — | — |
| ChenFig5_55 | 1 | — | 92 | — | — | — | — |
| ChenFig6_111 | 1 | — | 13 | — | — | — | — |
| ChenFig6_222 | 1 | — | 59 | — | — | — | — |
| ChenFig6_333 | 1 | — | 90 | — | — | — | — |
| ChenFig6_444 | 1 | — | 73 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | 46 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | 77 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | 59 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | 87 | — | — | — | — |

## 完工提案中位工期

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | 46 | — | — | — | — |
| Chen2011Big_22222 | 1 | — | 102 | — | — | — | — |
| Chen2011Big_33333 | 1 | — | 138 | — | — | — | — |
| ChenFig5_11 | 1 | — | 23 | — | — | — | — |
| ChenFig5_22 | 1 | — | 40 | — | — | — | — |
| ChenFig5_33 | 1 | — | 61 | — | — | — | — |
| ChenFig5_44 | 1 | — | 89 | — | — | — | — |
| ChenFig5_55 | 1 | — | 107 | — | — | — | — |
| ChenFig6_111 | 1 | — | 21 | — | — | — | — |
| ChenFig6_222 | 1 | — | 61 | — | — | — | — |
| ChenFig6_333 | 1 | — | 76 | — | — | — | — |
| ChenFig6_444 | 1 | — | 97 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | 592 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | 976 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | 1689 | — | — | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | 2418 | — | — | — | — |
