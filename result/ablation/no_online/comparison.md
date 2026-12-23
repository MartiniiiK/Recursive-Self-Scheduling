# RSS 配对消融

最终工期包含启动排程。相对变化为正表示变体工期更长。胜平负从变体角度统计。
未解 0 项，缺组 80 项，核验错误 0 项，警告 0 项。未通过核验的配对不参与比较。覆盖数见 macro_statistics.csv。

| 方法 | 实例数 | 配对数 | ΔC (%) | Anytime Gap (%) | 完工率 (%) | 胜/平/负 |
|---|---:|---:|---:|---:|---:|---:|
| w/o Online Learning | 16 | 0 | — | — | 61.17 | 0/0/0 |

## 最终交付工期

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | — | — | 39 | — | — |
| Chen2011Big_22222 | 1 | — | — | — | 69 | — | — |
| Chen2011Big_33333 | 1 | — | — | — | 99 | — | — |
| ChenFig5_11 | 1 | — | — | — | 21 | — | — |
| ChenFig5_22 | 1 | — | — | — | 37 | — | — |
| ChenFig5_33 | 1 | — | — | — | 57 | — | — |
| ChenFig5_44 | 1 | — | — | — | 78 | — | — |
| ChenFig5_55 | 1 | — | — | — | 103 | — | — |
| ChenFig6_111 | 1 | — | — | — | 21 | — | — |
| ChenFig6_222 | 1 | — | — | — | 44 | — | — |
| ChenFig6_333 | 1 | — | — | — | 64 | — | — |
| ChenFig6_444 | 1 | — | — | — | 87 | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | — | — | 480 | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | — | — | 803 | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | — | — | 1468 | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | — | — | 1868 | — | — |

## 在线最优工期

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | — | — | 39 | — | — |
| Chen2011Big_22222 | 1 | — | — | — | 69 | — | — |
| Chen2011Big_33333 | 1 | — | — | — | 99 | — | — |
| ChenFig5_11 | 1 | — | — | — | 21 | — | — |
| ChenFig5_22 | 1 | — | — | — | 37 | — | — |
| ChenFig5_33 | 1 | — | — | — | 57 | — | — |
| ChenFig5_44 | 1 | — | — | — | 78 | — | — |
| ChenFig5_55 | 1 | — | — | — | 103 | — | — |
| ChenFig6_111 | 1 | — | — | — | 21 | — | — |
| ChenFig6_222 | 1 | — | — | — | 44 | — | — |
| ChenFig6_333 | 1 | — | — | — | 64 | — | — |
| ChenFig6_444 | 1 | — | — | — | 87 | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | — | — | 480 | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | — | — | 803 | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | — | — | 1468 | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | — | — | 1868 | — | — |

## 首次达到最终工期的轮次

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | — | — | 58 | — | — |
| Chen2011Big_22222 | 1 | — | — | — | 84 | — | — |
| Chen2011Big_33333 | 1 | — | — | — | 58 | — | — |
| ChenFig5_11 | 1 | — | — | — | 1 | — | — |
| ChenFig5_22 | 1 | — | — | — | 6 | — | — |
| ChenFig5_33 | 1 | — | — | — | 34 | — | — |
| ChenFig5_44 | 1 | — | — | — | 51 | — | — |
| ChenFig5_55 | 1 | — | — | — | 62 | — | — |
| ChenFig6_111 | 1 | — | — | — | 12 | — | — |
| ChenFig6_222 | 1 | — | — | — | 6 | — | — |
| ChenFig6_333 | 1 | — | — | — | 38 | — | — |
| ChenFig6_444 | 1 | — | — | — | 12 | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | — | — | 72 | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | — | — | 90 | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | — | — | 56 | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | — | — | 75 | — | — |

## 完工提案中位工期

| 实例 | Seed | RSS | w/o Self-Distillation | w/o Experience Replay | w/o Online Learning | w/o Turn-wise Advantage | w/ GRPO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 1 | — | — | — | 64 | — | — |
| Chen2011Big_22222 | 1 | — | — | — | 120 | — | — |
| Chen2011Big_33333 | 1 | — | — | — | 127 | — | — |
| ChenFig5_11 | 1 | — | — | — | 27 | — | — |
| ChenFig5_22 | 1 | — | — | — | 47 | — | — |
| ChenFig5_33 | 1 | — | — | — | 65 | — | — |
| ChenFig5_44 | 1 | — | — | — | 85 | — | — |
| ChenFig5_55 | 1 | — | — | — | 109 | — | — |
| ChenFig6_111 | 1 | — | — | — | 31 | — | — |
| ChenFig6_222 | 1 | — | — | — | 62 | — | — |
| ChenFig6_333 | 1 | — | — | — | 108 | — | — |
| ChenFig6_444 | 1 | — | — | — | 107 | — | — |
| Huang2012Fig1RevisedBlocking_1111 | 1 | — | — | — | 723 | — | — |
| Huang2012Fig1RevisedBlocking_2222 | 1 | — | — | — | 1423 | — | — |
| Huang2012Fig1RevisedBlocking_3333 | 1 | — | — | — | 2355 | — | — |
| Huang2012Fig1RevisedBlocking_4444 | 1 | — | — | — | 2974 | — | — |
