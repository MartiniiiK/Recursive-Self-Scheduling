# agent_proposal/v2：Agent 自己生成或组合，结果与来源

- 协议：`agent_proposal/v2.2`；实例 `Chen2011Big_11112`（H=36，38 个变迁）
- 种子：71408（OS 抽取，已写入 `seed.json`）；起跑适配器 sha256：`2c25be30bf981e74`
- 交付：B0 43 → **40**（第 11 轮 generate） → **38**（第 24 轮 generate）；最终 **38**，严格下降 2 次
- 生成 665 条（中位 56，最好 38）；组合 19 条（中位 51，最好 43）
- 轮级判断：41/48 轮写出了有效判断（作者：base_instruct(no_adapter)；判断不进梯度）
- **有 7 轮没有有效判断**，这些轮次只凭证据提案，原文与失败原因记在 `round.claim_json` 与 `rounds.jsonl`。
- 本次运行写出的模型文件：**0** 个，共 0 字节

## 每八轮完整生成的质量

| 轮次 | 生成提案 | 验证完工 | 最低工期 | 完工中位 | 工期 ≤ B0 |
|---|---:|---:|---:|---:|---:|
| 1–8 | 112 | 112 | 47 | 61 | 0 |
| 9–16 | 107 | 107 | 40 | 52 | 3 |
| 17–24 | 114 | 114 | 38 | 53 | 4 |
| 25–32 | 117 | 117 | 45 | 56 | 0 |
| 33–40 | 108 | 108 | 41 | 56 | 1 |
| 41–48 | 107 | 107 | 43 | 57 | 1 |

## 每 8 轮的新完整路线

| 轮次 | 新完整路线 | 其中最低 | 严格下降 | 判断覆盖的观察项 |
|---|---:|---:|---:|---|
| 1–8 | 114 | 47 | 0 | 1/8 轮 |
| 9–16 | 108 | 40 | 1 | 4/8 轮 |
| 17–24 | 117 | 38 | 1 | 8/8 轮 |
| 25–32 | 118 | 43 | 0 | 8/8 轮 |
| 33–40 | 112 | 41 | 0 | 8/8 轮 |
| 41–48 | 115 | 43 | 0 | 8/8 轮 |

## 每轮的调度判断（事前写下，16 个槽共用）

| 轮 | thought | 读了哪几轮的经验 | 判断 | 观察项是否可核对 | 本轮结果 |
|---:|---|---|---|---|---|
| 1 | `th001` | r0/c2e2c63f | Use step 34 as a common reference point for all 16 schedules to ensure consistent timing a | unverified: names no measured field | 本轮新路线最低 47，累计 43，新完整路线 16 |
| 2 | `th002` | r0/fec3b45e, r0/c2e2c63f | Prioritize routes with J ≤ 43.5 and ensure at least 16 routes achieve J ≤ 43.5 in this rou | 可核对：43.0 | 本轮新路线最低 48，累计 43，新完整路线 12 |
| 3 | `th003` | r0/c2e2c63f | - | no observation | 本轮新路线最低 48，累计 43，新完整路线 14 |
| 4 | `th004` | r0/c2e2c63f | - | no observation | 本轮新路线最低 49，累计 43，新完整路线 14 |
| 5 | `th005` | r0/c2e2c63f | - | no observation | 本轮新路线最低 51，累计 43，新完整路线 15 |
| 6 | `th006` | r0/c2e2c63f | - | no observation | 本轮新路线最低 52，累计 43，新完整路线 15 |
| 7 | `th007` | r0/c2e2c63f | - | no observation | 本轮新路线最低 52，累计 43，新完整路线 15 |
| 8 | `th008` | r0/c2e2c63f | - | no observation | 本轮新路线最低 52，累计 43，新完整路线 13 |
| 9 | `th009` | r0/c2e2c63f | - | no observation | 本轮新路线最低 46，累计 43，新完整路线 13 |
| 10 | `th010` | r1/b5987dba, r7/201e0d78, r3/62d46ace | Use m1’s step 4 state as a target for early arrival and low remaining cost; adjust schedul | unverified: names no measured field | 本轮新路线最低 46，累计 43，新完整路线 14 |
| 11 | `th011` | r0/c2e2c63f | Use the same remaining cost (43) and step transitions as m1 to maintain cost stability and | unverified: names no measured field | 本轮新路线最低 40，累计 40，新完整路线 11 |
| 12 | `th012` | r11/705ec86f | Use generate in slot 15 for all sixteen schedules to achieve j = 40 | 可核对：40.0 | 本轮新路线最低 44，累计 40，新完整路线 13 |
| 13 | `th013` | r7/201e0d78, r1/b5987dba | Prioritize routes with lower j values, especially those that reach shared states with high | 可核对：47.0 | 本轮新路线最低 47，累计 40，新完整路线 14 |
| 14 | `th014` | r11/705ec86f | Generate 16 new routes that match m1's step 3 state, arrival 0, and remaining 40 to preser | unverified: names no measured field | 本轮新路线最低 42，累计 40，新完整路线 16 |
| 15 | `th015` | r0/c2e2c63f | Use step 2 state 9ac32658 as a benchmark for early convergence; ensure all sixteen schedul | 可核对：0.0 | 本轮新路线最低 43，累计 40，新完整路线 14 |
| 16 | `th016` | r0/fec3b45e, r0/c2e2c63f | Use m2’s order and state progression as a baseline for 16 new schedules, prioritizing step | 可核对：0.0 | 本轮新路线最低 44，累计 40，新完整路线 13 |
| 17 | `th017` | r0/c2e2c63f | Use the m1 step 2 state as a baseline for all sixteen schedules; prioritize transitions th | 可核对：0.0 | 本轮新路线最低 44，累计 40，新完整路线 14 |
| 18 | `th018` | r17/5e097c42, r17/29bf83d5 | Use m1’s step 4 as a template for 8 of the 16 schedules, focusing on early arrival and low | 可核对：6.0 | 本轮新路线最低 47，累计 40，新完整路线 13 |
| 19 | `th019` | r0/c2e2c63f | Use m1’s path with arrival step 4 remaining 38 as the baseline for 16 new routes, prioriti | 可核对：0.0 | 本轮新路线最低 45，累计 40，新完整路线 13 |
| 20 | `th020` | r7/201e0d78, r1/b5987dba | Use m1’s arrival step 4 as a template for 16 new schedules, prioritizing similar state tra | 可核对：5.0 | 本轮新路线最低 43，累计 40，新完整路线 16 |
| 21 | `th021` | r0/c2e2c63f, r0/fec3b45e | Six of the sixteen schedules will prioritize m1's route pattern, using its step 4 arrival  | 可核对：0.0 | 本轮新路线最低 42，累计 40，新完整路线 15 |
| 22 | `th022` | r21/b04edfcc, r19/66c7d72a, r20/332905a8 | Use m1’s order and timing to guide 16 schedules, focusing on early arrivals and efficient  | 可核对：5.0 | 本轮新路线最低 45，累计 40，新完整路线 15 |
| 23 | `th023` | r0/c2e2c63f | Use m1’s step 4 state as a baseline for 16 new routes, prioritizing similar arrival steps  | 可核对：0.0 | 本轮新路线最低 43，累计 40，新完整路线 16 |
| 24 | `th024` | r23/d109f4fc, r19/7b17d5e0, r21/b04edfcc | Prioritize schedules that mimic m3’s early arrival and low remaining cost, especially in s | 可核对：0.0 | 本轮新路线最低 38，累计 38，新完整路线 15 |
| 25 | `th025` | r0/c2e2c63f | Use m1’s step 4 state as a baseline for all 16 schedules; prioritize routes that match or  | 可核对：0.0 | 本轮新路线最低 43，累计 38，新完整路线 15 |
| 26 | `th026` | r17/cc40c027, r24/1784cb16 | Use m2’s arrival step 4 with remaining 38 as baseline; adjust all sixteen schedules to mat | 可核对：5.0 | 本轮新路线最低 48，累计 38，新完整路线 16 |
| 27 | `th027` | r11/705ec86f, r11/b7ae75f3 | Use m2’s arrival step 4 with remaining 41 as a baseline for scheduling, prioritizing route | 可核对：0.0 | 本轮新路线最低 45，累计 38，新完整路线 15 |
| 28 | `th028` | r24/1784cb16 | Use m2’s step 4 as a benchmark for step 3 in new schedules; adjust step 3 transitions to r | 可核对：0.0 | 本轮新路线最低 46，累计 38，新完整路线 15 |
| 29 | `th029` | r25/ba365a6d, r26/df239526 | Use m1’s arrival step 3 as a template for scheduling, prioritizing early arrival with low  | 可核对：0.0 | 本轮新路线最低 48，累计 38，新完整路线 14 |
| 30 | `th030` | r0/c2e2c63f | Use m1’s step 3 arrival with remaining 40 as baseline; adjust six schedules to match this  | 可核对：0.0 | 本轮新路线最低 51，累计 38，新完整路线 14 |
| 31 | `th031` | r0/c2e2c63f | Use m1's step 3 state (deffc944) as a baseline for 16 new schedules, ensuring step 3 arriv | 可核对：0.0 | 本轮新路线最低 47，累计 38，新完整路线 15 |
| 32 | `th032` | r0/c2e2c63f | Use m1’s step 3 arrival with remaining 40 as a baseline for 16 new schedules, adjusting tr | 可核对：0.0 | 本轮新路线最低 45，累计 38，新完整路线 14 |
| 33 | `th033` | r24/1784cb16 | Use m1's step 3 state (db4562d1) as a baseline for all sixteen schedules; ensure no schedu | 可核对：0.0 | 本轮新路线最低 50，累计 38，新完整路线 15 |
| 34 | `th034` | r0/c2e2c63f | Use m1's step 3 state (deffc944) as a baseline for 16 new routes, ensuring arrival step 3  | 可核对：0.0 | 本轮新路线最低 49，累计 38，新完整路线 13 |
| 35 | `th035` | r34/5b96a4e9, r33/afc09547 | Schedule 8 will prioritize m1’s early arrival pattern, using step 3 as a trigger for early | 可核对：3.0 | 本轮新路线最低 44，累计 38，新完整路线 14 |
| 36 | `th036` | r0/c2e2c63f | Use the 43 remaining at step 4 as a baseline to guide 16 new schedules to reduce remaining | 可核对：0.0 | 本轮新路线最低 41，累计 38，新完整路线 16 |
| 37 | `th037` | r0/c2e2c63f | Use the 9-point gap to prioritize schedules that reduce remaining cost by at least 9 in st | 可核对：0.0 | 本轮新路线最低 48，累计 38，新完整路线 15 |
| 38 | `th038` | r7/201e0d78, r1/b5987dba, r8/61c9a876 | Use m2's early efficiency (J=47) as a baseline for scheduling, prioritizing routes that ac | 可核对：5.0 | 本轮新路线最低 47，累计 38，新完整路线 15 |
| 39 | `th039` | r24/37e58848, r21/b04edfcc, r24/1784cb16 | Use m3’s consistent arrival 0 remaining 38 across all steps as a baseline for step-by-step | 可核对：5.0 | 本轮新路线最低 47，累计 38，新完整路线 12 |
| 40 | `th040` | r0/c2e2c63f | Use m1’s step 4 state as a baseline for step 4 arrival remaining, and adjust m2’s step 4 t | 可核对：0.0 | 本轮新路线最低 52，累计 38，新完整路线 12 |
| 41 | `th041` | r11/705ec86f, r14/411a7d4e | Adjust m1's route to reduce step 4 remaining by 2, aligning with m2’s tighter step 4 const | 可核对：0.0 | 本轮新路线最低 48，累计 38，新完整路线 13 |
| 42 | `th042` | r0/fec3b45e, r0/c2e2c63f | Sixteen schedules will prioritize m1’s path in step 4 to reduce remaining inventory by 3 u | 可核对：6.0 | 本轮新路线最低 45，累计 38，新完整路线 13 |
| 43 | `th043` | r0/c2e2c63f | Adjust 8 of the 16 schedules to reduce remaining capacity at step 4 by 3 units, targeting  | 可核对：0.0 | 本轮新路线最低 48，累计 38，新完整路线 15 |
| 44 | `th044` | r0/fec3b45e, r0/c2e2c63f | Six of the sixteen schedules will prioritize m1’s route structure, especially the T32-T16- | 可核对：6.0 | 本轮新路线最低 47，累计 38，新完整路线 14 |
| 45 | `th045` | r0/c2e2c63f | Use m1’s step 4 remaining 43 as a baseline to adjust step 4 firings in the sixteen schedul | 可核对：0.0 | 本轮新路线最低 49，累计 38，新完整路线 15 |
| 46 | `th046` | r36/06f95f3a, r35/858ad182, r37/b738776d | In the sixteen schedules of this round, prioritize routes that match m1’s step 4 state (eb | 可核对：0.0 | 本轮新路线最低 43，累计 38，新完整路线 15 |
| 47 | `th047` | r38/4c2605f2, r36/06f95f3a, r40/5f1e865c | Adjust route sequences to reduce step 4 remaining by prioritizing earlier firings of T16 a | 可核对：0.0 | 本轮新路线最低 49，累计 38，新完整路线 15 |
| 48 | `th048` | r21/b04edfcc, r24/408ab1b9 | Adjust schedules to prioritize earlier arrivals in step 4 by aligning with m1’s path, espe | 可核对：5.0 | 本轮新路线最低 49，累计 38，新完整路线 15 |

## 每轮

| 轮 | 生成/组合 | 生成最低 | 组合最低 | 本轮最低 | 本轮新路线最低 | 累计最低 | 来源 | 首次发现轮 | 完工中位 | 完工/16 | 组合新路线 | 被过滤的旧闭合 | 重选次数 | 检索/判断/生成/组合/提交 s |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 16/0 | 47 | NA | 47 | 47 | 43 | generate | 0 | 62 | 16/16 | 0 | 0 | 0 | 0.0/2.6/7.2/0.0/0.1 |
| 2 | 12/4 | 48 | NA | 48 | 48 | 43 | generate | 0 | 58 | 12/16 | 0 | 19 | 4 | 0.1/1.3/6.3/1.1/0.1 |
| 3 | 12/4 | 48 | 60 | 48 | 48 | 43 | generate | 0 | 58 | 14/16 | 2 | 59 | 3 | 0.1/3.6/5.8/9.4/0.1 |
| 4 | 14/2 | 49 | NA | 49 | 49 | 43 | generate | 0 | 62 | 14/16 | 0 | 62 | 1 | 0.1/4.6/6.6/5.6/0.1 |
| 5 | 15/1 | 51 | NA | 51 | 51 | 43 | generate | 0 | 64 | 15/16 | 0 | 28 | 1 | 0.1/4.5/7.1/0.2/0.2 |
| 6 | 15/1 | 52 | NA | 52 | 52 | 43 | generate | 0 | 63 | 15/16 | 0 | 1 | 1 | 0.1/4.4/7.0/0.4/0.1 |
| 7 | 15/1 | 52 | NA | 52 | 52 | 43 | generate | 0 | 60 | 15/16 | 0 | 84 | 1 | 0.1/4.3/7.0/0.2/0.1 |
| 8 | 13/3 | 52 | NA | 52 | 52 | 43 | generate | 0 | 65 | 13/16 | 0 | 104 | 3 | 0.1/4.7/7.1/10.5/0.1 |
| 9 | 13/3 | 46 | NA | 46 | 46 | 43 | generate | 0 | 50 | 13/16 | 0 | 113 | 2 | 0.1/5.1/6.3/8.5/0.1 |
| 10 | 14/2 | 46 | NA | 46 | 46 | 43 | generate | 0 | 53 | 14/16 | 0 | 4 | 1 | 0.1/1.5/9.4/12.4/0.1 |
| 11 | 11/5 | 40 | NA | 40 | 40 | 40 | generate | 11 | 50 | 11/16 | 0 | 5 | 5 | 0.1/1.1/6.5/1.9/0.2 |
| 12 | 13/3 | 44 | NA | 44 | 44 | 40 | generate | 11 | 52 | 13/16 | 0 | 30 | 2 | 0.1/2.0/9.6/10.1/0.1 |
| 13 | 14/2 | 47 | NA | 47 | 47 | 40 | generate | 11 | 54 | 14/16 | 0 | 7 | 2 | 0.1/1.5/8.3/8.5/0.1 |
| 14 | 16/0 | 42 | NA | 42 | 42 | 40 | generate | 11 | 52 | 16/16 | 0 | 0 | 0 | 0.1/3.2/9.3/0.0/0.1 |
| 15 | 14/2 | 43 | NA | 43 | 43 | 40 | generate | 11 | 51 | 14/16 | 0 | 77 | 0 | 0.1/1.6/7.1/6.0/0.1 |
| 16 | 12/4 | 44 | 45 | 44 | 44 | 40 | generate | 11 | 51 | 13/16 | 1 | 7 | 2 | 0.1/2.1/6.8/10.4/0.1 |
| 17 | 14/2 | 44 | NA | 44 | 44 | 40 | generate | 11 | 54 | 14/16 | 0 | 2 | 2 | 0.1/2.1/7.2/0.5/0.1 |
| 18 | 12/4 | 47 | 47 | 47 | 47 | 40 | generate | 11 | 56 | 13/16 | 1 | 329 | 4 | 0.1/1.9/7.5/16.2/0.1 |
| 19 | 13/3 | 45 | NA | 45 | 45 | 40 | generate | 11 | 56 | 13/16 | 0 | 3 | 3 | 0.1/2.1/7.8/1.2/0.1 |
| 20 | 16/0 | 43 | NA | 43 | 43 | 40 | generate | 11 | 52 | 16/16 | 0 | 0 | 0 | 0.1/1.7/10.0/0.0/0.1 |
| 21 | 15/1 | 42 | NA | 42 | 42 | 40 | generate | 11 | 54 | 15/16 | 0 | 1 | 1 | 0.1/2.3/8.4/0.3/0.1 |
| 22 | 14/2 | 45 | 51 | 45 | 45 | 40 | generate | 11 | 51 | 15/16 | 1 | 71 | 1 | 0.1/2.0/9.7/2.1/0.1 |
| 23 | 15/1 | 43 | 47 | 43 | 43 | 40 | generate | 11 | 54 | 16/16 | 1 | 0 | 0 | 0.1/1.9/7.8/0.4/0.1 |
| 24 | 15/1 | 38 | NA | 38 | 38 | 38 | generate | 24 | 49 | 15/16 | 0 | 7 | 0 | 0.1/1.7/9.8/4.6/0.2 |
| 25 | 14/2 | 46 | 43 | 43 | 43 | 38 | compose | 24 | 55 | 15/16 | 1 | 6 | 2 | 0.1/1.8/8.3/5.1/0.1 |
| 26 | 16/0 | 48 | NA | 48 | 48 | 38 | generate | 24 | 56 | 16/16 | 0 | 0 | 0 | 0.1/1.9/9.9/0.0/0.1 |
| 27 | 15/1 | 45 | NA | 45 | 45 | 38 | generate | 24 | 56 | 15/16 | 0 | 1 | 1 | 0.1/1.9/9.2/0.4/0.1 |
| 28 | 15/1 | 46 | NA | 46 | 46 | 38 | generate | 24 | 57 | 15/16 | 0 | 1 | 1 | 0.1/1.9/7.8/0.3/0.1 |
| 29 | 14/2 | 48 | NA | 48 | 48 | 38 | generate | 24 | 55 | 14/16 | 0 | 2 | 2 | 0.1/2.2/8.5/0.8/0.1 |
| 30 | 14/2 | 51 | NA | 51 | 51 | 38 | generate | 24 | 56 | 14/16 | 0 | 19 | 2 | 0.1/2.2/7.4/2.1/0.1 |
| 31 | 15/1 | 47 | NA | 47 | 47 | 38 | generate | 24 | 55 | 15/16 | 0 | 1 | 1 | 0.1/2.3/7.9/0.5/0.1 |
| 32 | 14/2 | 45 | NA | 45 | 45 | 38 | generate | 24 | 58 | 14/16 | 0 | 628 | 2 | 0.1/2.0/7.4/1.4/0.1 |
| 33 | 14/2 | 50 | 57 | 50 | 50 | 38 | generate | 24 | 57 | 15/16 | 1 | 2 | 1 | 0.1/1.8/8.3/5.2/0.1 |
| 34 | 12/4 | 49 | 56 | 49 | 49 | 38 | generate | 24 | 59 | 13/16 | 1 | 398 | 3 | 0.1/2.1/6.5/12.2/0.1 |
| 35 | 14/2 | 44 | NA | 44 | 44 | 38 | generate | 24 | 56 | 14/16 | 0 | 2 | 2 | 0.1/2.3/8.8/0.8/0.1 |
| 36 | 15/1 | 41 | 52 | 41 | 41 | 38 | generate | 24 | 54 | 16/16 | 1 | 1 | 0 | 0.1/1.9/7.9/0.6/0.1 |
| 37 | 15/1 | 48 | NA | 48 | 48 | 38 | generate | 24 | 58 | 15/16 | 0 | 122 | 1 | 0.1/2.0/8.2/0.3/0.1 |
| 38 | 15/1 | 47 | NA | 47 | 47 | 38 | generate | 24 | 54 | 15/16 | 0 | 0 | 0 | 0.2/2.3/10.7/5.6/0.1 |
| 39 | 12/4 | 47 | NA | 47 | 47 | 38 | generate | 24 | 54 | 12/16 | 0 | 416 | 2 | 0.1/2.1/8.2/27.0/0.1 |
| 40 | 11/5 | 52 | 53 | 52 | 52 | 38 | generate | 24 | 56 | 12/16 | 1 | 33 | 4 | 0.1/2.0/6.0/18.0/0.1 |
| 41 | 13/3 | 48 | NA | 48 | 48 | 38 | generate | 24 | 59 | 13/16 | 0 | 3 | 3 | 0.2/1.8/9.1/1.8/0.1 |
| 42 | 12/4 | 45 | 51 | 45 | 45 | 38 | generate | 24 | 54 | 13/16 | 1 | 543 | 3 | 0.1/2.1/7.0/14.6/0.1 |
| 43 | 14/2 | 48 | 48 | 48 | 48 | 38 | generate | 24 | 52 | 15/16 | 1 | 513 | 1 | 0.1/1.9/7.4/4.7/0.1 |
| 44 | 12/4 | 47 | 49 | 47 | 47 | 38 | generate | 24 | 58 | 14/16 | 2 | 906 | 4 | 0.1/2.3/8.0/12.3/0.1 |
| 45 | 15/1 | 49 | NA | 49 | 49 | 38 | generate | 24 | 60 | 15/16 | 0 | 1 | 1 | 0.1/2.0/8.0/0.3/0.1 |
| 46 | 14/2 | 43 | 46 | 43 | 43 | 38 | generate | 24 | 57 | 15/16 | 1 | 531 | 1 | 0.1/2.1/9.5/11.7/0.1 |
| 47 | 14/2 | 49 | 54 | 49 | 49 | 38 | generate | 24 | 56 | 15/16 | 1 | 702 | 1 | 0.2/2.0/10.5/7.6/0.1 |
| 48 | 13/3 | 51 | 49 | 49 | 49 | 38 | compose | 24 | 55 | 15/16 | 2 | 7 | 2 | 0.1/1.9/8.2/8.1/0.1 |

## 破纪录链（每条都从初态重放）

- 第 11 轮：43 → **40**，来源 `generate`，候选 `r11-generate-15`
  - 计划与执行不同的位置 25/36，插入 0 次。
  - 原计划：16 32 10 0 22 1 2 17 32 27 11 12 33 18 34 35 28 36 13 33 3 37 4 19 34 9 20 35 14 15 29 21 30 31 36 37
  - 实际执行：16 32 10 0 22 1 17 27 11 2 33 32 18 34 35 36 33 3 12 13 37 19 28 34 35 20 14 15 29 4 9 21 30 31 36 37
- 第 24 轮：40 → **38**，来源 `generate`，候选 `r24-generate-9`
  - 计划与执行不同的位置 20/36，插入 0 次。
  - 原计划：0 32 22 10 11 12 5 32 27 16 33 34 17 35 28 36 18 33 6 34 13 19 29 35 20 30 31 14 7 21 36 37 8 9 37 15
  - 实际执行：0 32 22 10 11 12 5 27 16 33 32 34 17 35 28 36 33 13 29 18 19 6 30 31 14 7 37 34 35 20 21 36 8 9 37 15
- 最终 `best_trace.json`：J=38，逐步耗时见该文件。

## 一条真实的组合链

- 第 25 轮 槽位 14：组合 J=43，用 2 个片段，631ccfa5689a072f[0:33) + fec3b45ecf7821c2[33:36)
  - 选交汇状态 `0db7b42e`（第 35 步）
  - 选片段 5bea36f82c0d535a[0:35) 本段 40（闭合区间）
  - 选交汇状态 `0db7b42e`（第 35 步）
  - 选片段 411a7d4e380b408b[0:35) 本段 35（闭合区间）

## 每 8 轮的训练

| 块 | 轮 | 槽位 | 生成 | 组合 | 组大小 | 入训 | 单例 | 跳过 | 非零优势 | 审计中位 | 更新前版本 | 更新后版本 |
|---:|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|---|
| 1 | [1, 2, 3, 4, 5, 6, 7, 8] | 128 | 112 | 16 | [12, 13, 14, 15, 16] | 112 | 0 | 0 | 112 | 0.0032 | f8f19696df1f5ddb83bac14c | 0eff4e68c8e9275b79cad2ce |
| 2 | [9, 10, 11, 12, 13, 14, 15, 16] | 128 | 107 | 21 | [11, 12, 13, 14, 16] | 107 | 0 | 0 | 107 | 0.0031 | 0eff4e68c8e9275b79cad2ce | 2438c884d4fd5d6dce525758 |
| 3 | [17, 18, 19, 20, 21, 22, 23, 24] | 128 | 114 | 14 | [12, 13, 14, 15, 16] | 114 | 0 | 0 | 114 | 0.0031 | 2438c884d4fd5d6dce525758 | cdf7de9cdad77921e136c7bc |
| 4 | [25, 26, 27, 28, 29, 30, 31, 32] | 128 | 117 | 11 | [14, 15, 16] | 117 | 0 | 0 | 117 | 0.0028 | cdf7de9cdad77921e136c7bc | 0b017e422842b36a81525b6a |
| 5 | [33, 34, 35, 36, 37, 38, 39, 40] | 128 | 108 | 20 | [11, 12, 14, 15] | 108 | 0 | 0 | 108 | 0.0026 | 0b017e422842b36a81525b6a | d62a478dbb9800ddf4a83fa9 |
| 6 | [41, 42, 43, 44, 45, 46, 47, 48] | 128 | 107 | 21 | [12, 13, 14, 15] | 107 | 0 | 0 | 107 | 0.0019 | d62a478dbb9800ddf4a83fa9 | fdb569973cd536b008264684 |

- 下一块首次采样所用的策略版本：none (last block of this run)

## 离线对照（运行结束后只读计算）

| 轮 | Agent 累计最低 | 已观察图最低 | 差值 |
|---:|---:|---:|---:|
| 0 | NA | 43 | NA |
| 4 | 47 | 43 | 4 |
| 8 | 47 | 43 | 4 |
| 12 | 40 | 40 | 0 |
| 16 | 40 | 39 | 1 |
| 20 | 40 | 39 | 1 |
| 24 | 38 | 38 | 0 |
| 28 | 38 | 38 | 0 |
| 32 | 38 | 38 | 0 |
| 36 | 38 | 38 | 0 |
| 40 | 38 | 38 | 0 |
| 44 | 38 | 38 | 0 |
| 48 | 38 | 38 | 0 |

该表只由事后报告读取；离线值不是本轮交付，也不参与停止。组合复用已观察的动作边，它可以拼出新的完整路线，但不产生新的物理边。

