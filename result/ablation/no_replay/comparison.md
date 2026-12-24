# RSS 配对消融

最终工期包含启动排程。相对变化为正表示变体工期更长。胜平负从变体角度统计。
未解 0 项，缺组 80 项，核验错误 0 项，警告 0 项。未通过核验的配对不参与比较。覆盖数见 macro_statistics.csv。

| 方法 | 实例数 | 配对数 | ΔC (%) | Anytime Gap (%) | 完工率 (%) | 胜/平/负 |
|---|---:|---:|---:|---:|---:|---:|
| w/o Experience Replay | 16 | 0 | — | — | 90.42 | 0/0/0 |

## 最终交付工期

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | — | 38 | — | — | — |
| Chen2011Big_22222 | 1 | — | — | 60 | — | — | — |
| Chen2011Big_33333 | 1 | — | — | 83 | — | — | — |
| ChenFig5_11 | 1 | — | — | 21 | — | — | — |
| ChenFig5_22 | 1 | — | — | 42 | — | — | — |
| ChenFig5_33 | 1 | — | — | 60 | — | — | — |
| ChenFig5_44 | 1 | — | — | 88 | — | — | — |
| ChenFig5_55 | 1 | — | — | 109 | — | — | — |
| ChenFig6_111 | 1 | — | — | 21 | — | — | — |
| ChenFig6_222 | 1 | — | — | 36 | — | — | — |
| ChenFig6_333 | 1 | — | — | 60 | — | — | — |
| ChenFig6_444 | 1 | — | — | 97 | — | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | — | 559 | — | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | — | 1073 | — | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | — | 1243 | — | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | — | 2107 | — | — | — |

## 在线最优工期

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | — | 38 | — | — | — |
| Chen2011Big_22222 | 1 | — | — | 60 | — | — | — |
| Chen2011Big_33333 | 1 | — | — | 83 | — | — | — |
| ChenFig5_11 | 1 | — | — | 21 | — | — | — |
| ChenFig5_22 | 1 | — | — | 49 | — | — | — |
| ChenFig5_33 | 1 | — | — | 60 | — | — | — |
| ChenFig5_44 | 1 | — | — | 88 | — | — | — |
| ChenFig5_55 | 1 | — | — | 109 | — | — | — |
| ChenFig6_111 | 1 | — | — | 21 | — | — | — |
| ChenFig6_222 | 1 | — | — | 36 | — | — | — |
| ChenFig6_333 | 1 | — | — | 60 | — | — | — |
| ChenFig6_444 | 1 | — | — | 97 | — | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | — | 559 | — | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | — | 1102 | — | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | — | 1243 | — | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | — | 2107 | — | — | — |

## 首次达到最终工期的轮次

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | — | 84 | — | — | — |
| Chen2011Big_22222 | 1 | — | — | 52 | — | — | — |
| Chen2011Big_33333 | 1 | — | — | 70 | — | — | — |
| ChenFig5_11 | 1 | — | — | 41 | — | — | — |
| ChenFig5_22 | 1 | — | — | 0 | — | — | — |
| ChenFig5_33 | 1 | — | — | 6 | — | — | — |
| ChenFig5_44 | 1 | — | — | 22 | — | — | — |
| ChenFig5_55 | 1 | — | — | 15 | — | — | — |
| ChenFig6_111 | 1 | — | — | 6 | — | — | — |
| ChenFig6_222 | 1 | — | — | 33 | — | — | — |
| ChenFig6_333 | 1 | — | — | 37 | — | — | — |
| ChenFig6_444 | 1 | — | — | 24 | — | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | — | 8 | — | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | — | 0 | — | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | — | 71 | — | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | — | 59 | — | — | — |

## 完工提案中位工期

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | — | 47 | — | — | — |
| Chen2011Big_22222 | 1 | — | — | 69 | — | — | — |
| Chen2011Big_33333 | 1 | — | — | 107 | — | — | — |
| ChenFig5_11 | 1 | — | — | 22 | — | — | — |
| ChenFig5_22 | 1 | — | — | 49 | — | — | — |
| ChenFig5_33 | 1 | — | — | 60 | — | — | — |
| ChenFig5_44 | 1 | — | — | 88 | — | — | — |
| ChenFig5_55 | 1 | — | — | 111 | — | — | — |
| ChenFig6_111 | 1 | — | — | 21 | — | — | — |
| ChenFig6_222 | 1 | — | — | 36 | — | — | — |
| ChenFig6_333 | 1 | — | — | 64 | — | — | — |
| ChenFig6_444 | 1 | — | — | 97 | — | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | — | 559 | — | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | — | 1273 | — | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | — | 1524 | — | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | — | 2260 | — | — | — |
