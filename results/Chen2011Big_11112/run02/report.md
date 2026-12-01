# agent_proposal/v2：Agent 自己生成或组合，结果与来源

- 协议：`agent_proposal/v2.2`；实例 `Chen2011Big_11112`（H=36，38 个变迁）
- 种子：61386（OS 抽取，已写入 `seed.json`）；起跑适配器 sha256：`2c25be30bf981e74`
- 交付：B0 40 → **39**（第 35 轮 generate）；最终 **39**，严格下降 1 次
- 生成 642 条（中位 57，最好 39）；组合 22 条（中位 53，最好 40）
- 轮级判断：48/48 轮写出了有效判断（作者：base_instruct(no_adapter)；判断不进梯度）
- 本次运行写出的模型文件：**0** 个，共 0 字节

## 每八轮完整生成的质量

| 轮次 | 生成提案 | 验证完工 | 最低工期 | 完工中位 | 工期 ≤ B0 |
|---|---:|---:|---:|---:|---:|
| 1–8 | 106 | 106 | 43 | 61 | 0 |
| 9–16 | 113 | 113 | 46 | 60 | 0 |
| 17–24 | 98 | 98 | 44 | 58 | 0 |
| 25–32 | 111 | 111 | 46 | 55 | 0 |
| 33–40 | 106 | 106 | 39 | 50 | 1 |
| 41–48 | 108 | 108 | 41 | 55 | 0 |

## 每 8 轮的新完整路线

| 轮次 | 新完整路线 | 其中最低 | 严格下降 | 判断覆盖的观察项 |
|---|---:|---:|---:|---|
| 1–8 | 108 | 40 | 0 | 8/8 轮 |
| 9–16 | 115 | 46 | 0 | 8/8 轮 |
| 17–24 | 104 | 44 | 0 | 8/8 轮 |
| 25–32 | 114 | 46 | 0 | 8/8 轮 |
| 33–40 | 111 | 39 | 1 | 7/8 轮 |
| 41–48 | 111 | 40 | 0 | 7/8 轮 |

## 每轮的调度判断（事前写下，16 个槽共用）

| 轮 | thought | 读了哪几轮的经验 | 判断 | 观察项是否可核对 | 本轮结果 |
|---:|---|---|---|---|---|
| 1 | `th001` | r0/0db5cdac | Use step 3 arrival as anchor; adjust schedules to match state d029926f at step 3 to reduce | 可核对：0.0 | 本轮新路线最低 40，累计 40，新完整路线 16 |
| 2 | `th002` | r0/0db5cdac | All sixteen schedules will aim for step 3 state 2d2a5065 with remaining 40 to match the be | 可核对：0.0 | 本轮新路线最低 51，累计 40，新完整路线 9 |
| 3 | `th003` | r0/fec3b45e, r0/0db5cdac | 16 schedules will prioritize m2’s order to achieve earlier arrival with same remaining cos | 可核对：0.0 | 本轮新路线最低 53，累计 40，新完整路线 13 |
| 4 | `th004` | r0/0db5cdac | Use m1’s step 4 as baseline; all 16 schedules will match or improve on its 40.0 remaining. | 可核对：0.0 | 本轮新路线最低 43，累计 40，新完整路线 13 |
| 5 | `th005` | r0/0db5cdac | Run all 16 schedules with step 4 remaining ≤ 40 to prioritize paths matching m1’s efficien | 可核对：0.0 | 本轮新路线最低 49，累计 40，新完整路线 15 |
| 6 | `th006` | r1/15737cd1, r1/1dd58364 | prioritize m2’s path in 16 schedules due to earlier arrival and shared state consistency | 可核对：6.0 | 本轮新路线最低 49，累计 40，新完整路线 14 |
| 7 | `th007` | r0/0db5cdac | Use m1’s step 4 state as baseline; prioritize schedules matching its firing sequence to ma | 可核对：0.0 | 本轮新路线最低 51，累计 40，新完整路线 13 |
| 8 | `th008` | r0/0db5cdac | All 16 schedules will prioritize m1’s step 4 to maintain 40.0 remaining. | 可核对：0.0 | 本轮新路线最低 52，累计 40，新完整路线 15 |
| 9 | `th009` | r0/fec3b45e, r0/0db5cdac | 8 schedules will replay m1 with J=46, 8 will replay m2 with J=40 to compare arrival step 4 | 可核对：6.0 | 本轮新路线最低 51，累计 40，新完整路线 15 |
| 10 | `th010` | r0/0db5cdac | 16 schedules will replay m1’s step 4 state with identical remaining 40 to match observed s | 可核对：0.0 | 本轮新路线最低 48，累计 40，新完整路线 13 |
| 11 | `th011` | r0/0db5cdac | All sixteen schedules will replay m1’s step 4 state to maintain 40.0 remaining | 可核对：0.0 | 本轮新路线最低 46，累计 40，新完整路线 13 |
| 12 | `th012` | r0/0db5cdac | All 16 schedules will replay m1’s step 4 state to maintain 40.0 remaining | 可核对：0.0 | 本轮新路线最低 50，累计 40，新完整路线 14 |
| 13 | `th013` | r11/fb928813, r9/5ee7e5ae | Prioritize m1’s step 27 path for 8 schedules, adjust m2’s early steps to match m1’s effici | 可核对：43.0 | 本轮新路线最低 52，累计 40，新完整路线 15 |
| 14 | `th014` | r0/0db5cdac | 8 schedules will prioritize m1 step 27 to reduce remaining, 8 will mirror m2 to balance lo | 可核对：22.0 | 本轮新路线最低 52，累计 40，新完整路线 14 |
| 15 | `th015` | r0/fec3b45e, r0/0db5cdac | 8 schedules will prioritize m1’s early progress, 8 will follow m2’s stable path | 可核对：40.0 | 本轮新路线最低 52，累计 40，新完整路线 15 |
| 16 | `th016` | r0/0db5cdac | Use T16 and T32 early to match m1’s efficiency; replay with T32 at step 2 to reduce remain | 可核对：0.0 | 本轮新路线最低 50，累计 40，新完整路线 16 |
| 17 | `th017` | r0/0db5cdac, r0/fec3b45e | All sixteen schedules will prioritize T16 early to match m1’s efficient path and maintain  | 可核对：0.0 | 本轮新路线最低 46，累计 40，新完整路线 11 |
| 18 | `th018` | r0/fec3b45e, r0/0db5cdac | Schedule m2’s order first to reduce latency; insert m1 later to balance cost and timing | 可核对：40.0 | 本轮新路线最低 44，累计 40，新完整路线 15 |
| 19 | `th019` | r0/fec3b45e, r0/0db5cdac | adjust m1’s order to reduce delay at step 4 by reordering T32/T33 | 可核对：40.0 | 本轮新路线最低 56，累计 40，新完整路线 12 |
| 20 | `th020` | r17/6234861e, r18/7526511e | schedule 8 routes to reach step 4 earlier, prioritizing m2’s path to reduce shared cost at | 可核对：3.0 | 本轮新路线最低 46，累计 40，新完整路线 12 |
| 21 | `th021` | r0/0db5cdac | 8 schedules will prioritize step 4 transitions to exploit low shared count and reduce cong | 可核对：0.0 | 本轮新路线最低 46，累计 40，新完整路线 12 |
| 22 | `th022` | r0/0db5cdac | prioritize routes with low shared count at step 4 in new schedules to reduce redundancy | 可核对：0.0 | 本轮新路线最低 50，累计 40，新完整路线 15 |
| 23 | `th023` | r0/0db5cdac | Prioritize routes with low shared counts at step 4 in new schedules to reduce redundancy | 可核对：0.0 | 本轮新路线最低 54，累计 40，新完整路线 15 |
| 24 | `th024` | r3/95b875bf, r1/1dd58364 | Prioritize routes with lower shared counts in step 4 to reduce redundancy | 可核对：5.0 | 本轮新路线最低 46，累计 40，新完整路线 12 |
| 25 | `th025` | r0/0db5cdac | prioritize routes with low shared count at step 4 in next 16 schedules | 可核对：0.0 | 本轮新路线最低 48，累计 40，新完整路线 15 |
| 26 | `th026` | r0/0db5cdac | prioritize schedules matching m1’s step 4 state to exploit low shared count | 可核对：0.0 | 本轮新路线最低 47，累计 40，新完整路线 15 |
| 27 | `th027` | r0/0db5cdac | prioritize routes with low shared count at step 4 to reduce redundancy | 可核对：0.0 | 本轮新路线最低 48，累计 40，新完整路线 15 |
| 28 | `th028` | r0/0db5cdac | prioritize routes with lower shared count at step 4 to reduce redundancy | 可核对：0.0 | 本轮新路线最低 47，累计 40，新完整路线 13 |
| 29 | `th029` | r10/eaf20101, r14/e1a42f0e, r16/ed66d30d | Prioritize routes with lower shared counts at equivalent cost to reduce redundancy | 可核对：0.0 | 本轮新路线最低 48，累计 40，新完整路线 13 |
| 30 | `th030` | r0/0db5cdac | 8 schedules will prioritize step 4 paths to reduce shared count; 8 will explore alternativ | 可核对：0.0 | 本轮新路线最低 49，累计 40，新完整路线 15 |
| 31 | `th031` | r0/0db5cdac | prioritize routes with low shared count at step 4 in new schedules | 可核对：0.0 | 本轮新路线最低 46，累计 40，新完整路线 14 |
| 32 | `th032` | r0/0db5cdac | 8 schedules will prioritize step 4’s low shared count to reduce congestion; 8 will follow  | 可核对：0.0 | 本轮新路线最低 46，累计 40，新完整路线 14 |
| 33 | `th033` | r0/fec3b45e, r0/0db5cdac | prioritize m1's arrival step 4 for next round's route construction due to higher shared co | unverified: names no measured field | 本轮新路线最低 43，累计 40，新完整路线 13 |
| 34 | `th034` | r33/b14794a6, r33/f2de4007 | prioritize schedules with earlier reductions in remaining cost, especially after step 4 | 可核对：38.0 | 本轮新路线最低 48，累计 40，新完整路线 14 |
| 35 | `th035` | r3/95b875bf, r8/c2c52d1d, r1/15737cd1 | prioritize m3’s path in 16 schedules due to earlier reduction; use m1’s structure for cons | 可核对：48.0 | 本轮新路线最低 39，累计 39，新完整路线 14 |
| 36 | `th036` | r0/0db5cdac, r0/fec3b45e | prioritize m1’s order in 8 schedules, vary T32/T0 timing in 8 others | 可核对：40.0 | 本轮新路线最低 41，累计 39，新完整路线 16 |
| 37 | `th037` | r35/a2ce70dc, r33/64dfb010 | Sixteen schedules will prioritize m1’s path to maintain lower remaining cost at step 4. | 可核对：39.0 | 本轮新路线最低 43，累计 39，新完整路线 13 |
| 38 | `th038` | r0/0db5cdac | Use m1’s step 4 remaining 40 as baseline; adjust m2 to match or improve by reducing step 4 | 可核对：40.0 | 本轮新路线最低 46，累计 39，新完整路线 14 |
| 39 | `th039` | r27/9b88f054, r30/08bafd82, r31/3cfe553d | Prioritize m1’s step 4 efficiency; use m2’s T33/T34 balance in later transitions | 可核对：46.0 | 本轮新路线最低 41，累计 39，新完整路线 13 |
| 40 | `th040` | r0/0db5cdac | Set 8 schedules to replay m1 route with J=40, 36 firings; 8 to explore new paths with J=41 | 可核对：40.0 | 本轮新路线最低 45，累计 39，新完整路线 14 |
| 41 | `th041` | r32/baa02601, r31/3cfe553d | Sixteen schedules will prioritize m1’s path to reduce step 4 remaining below 44. | 可核对：42.0 | 本轮新路线最低 48，累计 39，新完整路线 16 |
| 42 | `th042` | r35/a2ce70dc | Sixteen schedules will prioritize m1’s step 4 state to maintain remaining 39, avoiding ste | 可核对：39.0 | 本轮新路线最低 48，累计 39，新完整路线 11 |
| 43 | `th043` | r35/a2ce70dc | Use m1’s step 4 state to guide 16 schedules to maintain low remaining cost, prioritizing p | 可核对：39.0 | 本轮新路线最低 47，累计 39，新完整路线 16 |
| 44 | `th044` | r0/0db5cdac | all sixteen schedules will prioritize step 4 cut points to reduce remaining count below 40 | 可核对：40.0 | 本轮新路线最低 40，累计 39，新完整路线 14 |
| 45 | `th045` | r0/0db5cdac | All 16 schedules will prioritize reducing remaining count below 40 in step 4 | unverified: names no measured field | 本轮新路线最低 48，累计 39，新完整路线 12 |
| 46 | `th046` | r40/7a432240, r35/a2ce70dc, r40/81b4da57 | Prioritize routes with earlier arrivals in step 3 to reduce latency. | 可核对：6.0 | 本轮新路线最低 48，累计 39，新完整路线 13 |
| 47 | `th047` | r35/a2ce70dc, r36/c8c376e3 | Use m1’s step 3 arrival to trigger earlier transitions in 8 schedules, prioritizing step 3 | 可核对：0.0 | 本轮新路线最低 50，累计 39，新完整路线 14 |
| 48 | `th048` | r11/d1c86b86, r16/79ea2e8a, r12/c4a40e57 | Use m1’s step 3 arrival 0 as baseline for step 3 in all 16 schedules | 可核对：0.0 | 本轮新路线最低 49，累计 39，新完整路线 15 |

## 每轮

| 轮 | 生成/组合 | 生成最低 | 组合最低 | 本轮最低 | 本轮新路线最低 | 累计最低 | 来源 | 首次发现轮 | 完工中位 | 完工/16 | 组合新路线 | 被过滤的旧闭合 | 重选次数 | 检索/判断/生成/组合/提交 s |
|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 14/2 | 49 | 40 | 40 | 40 | 40 | compose | 0 | 57 | 16/16 | 2 | 0 | 0 | 0.1/1.3/6.6/0.6/0.1 |
| 2 | 9/7 | 51 | NA | 51 | 51 | 40 | generate | 0 | 60 | 9/16 | 0 | 54 | 5 | 0.1/1.4/4.8/22.1/0.1 |
| 3 | 13/3 | 53 | NA | 53 | 53 | 40 | generate | 0 | 64 | 13/16 | 0 | 5 | 2 | 0.1/1.3/7.0/11.1/0.1 |
| 4 | 13/3 | 43 | NA | 43 | 43 | 40 | generate | 0 | 59 | 13/16 | 0 | 40 | 1 | 0.1/1.4/6.5/9.7/0.1 |
| 5 | 15/1 | 49 | NA | 49 | 49 | 40 | generate | 0 | 60 | 15/16 | 0 | 0 | 0 | 0.1/1.4/7.5/2.7/0.1 |
| 6 | 14/2 | 49 | NA | 49 | 49 | 40 | generate | 0 | 63 | 14/16 | 0 | 0 | 0 | 0.1/1.2/8.0/8.7/0.1 |
| 7 | 13/3 | 51 | NA | 51 | 51 | 40 | generate | 0 | 65 | 13/16 | 0 | 5 | 1 | 0.1/1.4/6.6/9.2/0.1 |
| 8 | 15/1 | 52 | NA | 52 | 52 | 40 | generate | 0 | 62 | 15/16 | 0 | 1 | 1 | 0.1/1.4/7.3/0.2/0.1 |
| 9 | 15/1 | 51 | NA | 51 | 51 | 40 | generate | 0 | 59 | 15/16 | 0 | 1 | 1 | 0.1/1.9/9.1/0.4/0.1 |
| 10 | 12/4 | 48 | 60 | 48 | 48 | 40 | generate | 0 | 59 | 13/16 | 1 | 7 | 1 | 0.1/1.4/7.0/11.6/0.1 |
| 11 | 13/3 | 46 | NA | 46 | 46 | 40 | generate | 0 | 62 | 13/16 | 0 | 8 | 3 | 0.1/1.5/6.7/9.6/0.1 |
| 12 | 14/2 | 50 | NA | 50 | 50 | 40 | generate | 0 | 62 | 14/16 | 0 | 2 | 2 | 0.1/1.5/7.1/0.5/0.1 |
| 13 | 15/1 | 52 | NA | 52 | 52 | 40 | generate | 0 | 61 | 15/16 | 0 | 37 | 0 | 0.1/1.4/8.8/3.5/0.1 |
| 14 | 13/3 | 52 | 61 | 52 | 52 | 40 | generate | 0 | 60 | 14/16 | 1 | 36 | 2 | 0.1/1.4/6.7/1.4/0.1 |
| 15 | 15/1 | 52 | NA | 52 | 52 | 40 | generate | 0 | 62 | 15/16 | 0 | 4 | 0 | 0.1/1.5/9.2/4.1/0.1 |
| 16 | 16/0 | 50 | NA | 50 | 50 | 40 | generate | 0 | 60 | 16/16 | 0 | 0 | 0 | 0.1/1.6/8.0/0.0/0.1 |
| 17 | 9/7 | 46 | 55 | 46 | 46 | 40 | generate | 0 | 58 | 11/16 | 2 | 27 | 4 | 0.1/1.4/5.2/22.5/0.1 |
| 18 | 14/2 | 44 | 60 | 44 | 44 | 40 | generate | 0 | 57 | 15/16 | 1 | 11 | 1 | 0.1/1.4/7.7/5.9/0.1 |
| 19 | 12/4 | 56 | NA | 56 | 56 | 40 | generate | 0 | 62 | 12/16 | 0 | 11 | 3 | 0.1/1.4/6.7/16.4/0.1 |
| 20 | 12/4 | 46 | NA | 46 | 46 | 40 | generate | 0 | 59 | 12/16 | 0 | 4 | 4 | 0.1/1.4/7.4/1.7/0.1 |
| 21 | 11/5 | 48 | 46 | 46 | 46 | 40 | compose | 0 | 56 | 12/16 | 1 | 101 | 4 | 0.1/1.5/5.8/15.9/0.1 |
| 22 | 15/1 | 50 | NA | 50 | 50 | 40 | generate | 0 | 57 | 15/16 | 0 | 1 | 1 | 0.1/1.4/7.6/0.2/0.1 |
| 23 | 15/1 | 54 | NA | 54 | 54 | 40 | generate | 0 | 57 | 15/16 | 0 | 1 | 1 | 0.1/1.4/7.6/0.3/0.1 |
| 24 | 10/6 | 46 | 61 | 46 | 46 | 40 | generate | 0 | 60 | 12/16 | 2 | 39 | 4 | 0.1/1.4/6.1/23.9/0.1 |
| 25 | 14/2 | 48 | 56 | 48 | 48 | 40 | generate | 0 | 56 | 15/16 | 1 | 5 | 1 | 0.1/1.4/7.2/5.0/0.1 |
| 26 | 14/2 | 47 | 55 | 47 | 47 | 40 | generate | 0 | 55 | 15/16 | 1 | 18 | 2 | 0.1/1.3/8.2/5.8/0.1 |
| 27 | 15/1 | 48 | NA | 48 | 48 | 40 | generate | 0 | 55 | 15/16 | 0 | 1 | 1 | 0.1/1.2/7.7/0.3/0.1 |
| 28 | 13/3 | 47 | NA | 47 | 47 | 40 | generate | 0 | 54 | 13/16 | 0 | 3 | 2 | 0.1/1.3/6.8/10.8/0.1 |
| 29 | 13/3 | 48 | NA | 48 | 48 | 40 | generate | 0 | 54 | 13/16 | 0 | 0 | 0 | 0.2/1.4/9.2/19.9/0.1 |
| 30 | 15/1 | 49 | NA | 49 | 49 | 40 | generate | 0 | 58 | 15/16 | 0 | 1 | 1 | 0.1/1.5/7.7/0.3/0.1 |
| 31 | 13/3 | 46 | 63 | 46 | 46 | 40 | generate | 0 | 54 | 14/16 | 1 | 9 | 2 | 0.1/1.3/6.8/7.5/0.1 |
| 32 | 14/2 | 46 | NA | 46 | 46 | 40 | generate | 0 | 54 | 14/16 | 0 | 2 | 2 | 0.1/1.5/7.3/6.8/0.1 |
| 33 | 11/5 | 43 | 45 | 43 | 43 | 40 | generate | 0 | 46 | 14/16 | 3 | 168 | 4 | 0.1/1.6/6.3/12.3/0.1 |
| 34 | 14/2 | 48 | NA | 48 | 48 | 40 | generate | 0 | 54 | 14/16 | 0 | 133 | 1 | 0.2/1.2/9.5/12.4/0.1 |
| 35 | 14/2 | 39 | NA | 39 | 39 | 39 | generate | 35 | 48 | 14/16 | 0 | 300 | 1 | 0.1/1.3/9.1/11.5/0.2 |
| 36 | 15/1 | 41 | 50 | 41 | 41 | 39 | generate | 35 | 50 | 16/16 | 1 | 1 | 0 | 0.1/1.2/8.4/0.6/0.1 |
| 37 | 13/3 | 43 | NA | 43 | 43 | 39 | generate | 35 | 51 | 13/16 | 0 | 118 | 2 | 0.1/1.5/8.0/13.2/0.1 |
| 38 | 13/3 | 46 | 46 | 46 | 46 | 39 | compose | 35 | 50 | 14/16 | 1 | 5 | 2 | 0.1/1.5/6.9/1.6/0.1 |
| 39 | 12/4 | 41 | 48 | 41 | 41 | 39 | generate | 35 | 53 | 13/16 | 1 | 165 | 2 | 0.2/1.3/8.6/19.6/0.1 |
| 40 | 14/2 | 45 | NA | 45 | 45 | 39 | generate | 35 | 50 | 14/16 | 0 | 165 | 1 | 0.1/1.6/7.3/6.2/0.1 |
| 41 | 16/0 | 48 | NA | 48 | 48 | 39 | generate | 35 | 54 | 16/16 | 0 | 0 | 0 | 0.1/1.6/9.7/0.0/0.1 |
| 42 | 11/5 | 48 | NA | 48 | 48 | 39 | generate | 35 | 55 | 11/16 | 0 | 364 | 4 | 0.1/1.5/5.9/18.9/0.1 |
| 43 | 16/0 | 47 | NA | 47 | 47 | 39 | generate | 35 | 54 | 16/16 | 0 | 0 | 0 | 0.1/1.5/8.2/0.0/0.1 |
| 44 | 12/4 | 41 | 40 | 40 | 40 | 39 | compose | 35 | 54 | 14/16 | 2 | 726 | 3 | 0.1/1.2/6.4/7.2/0.1 |
| 45 | 12/4 | 48 | NA | 48 | 48 | 39 | generate | 35 | 54 | 12/16 | 0 | 397 | 3 | 0.1/1.3/6.4/14.1/0.1 |
| 46 | 13/3 | 48 | NA | 48 | 48 | 39 | generate | 35 | 57 | 13/16 | 0 | 5 | 3 | 0.1/1.1/8.6/1.5/0.1 |
| 47 | 14/2 | 50 | NA | 50 | 50 | 39 | generate | 35 | 56 | 14/16 | 0 | 2 | 2 | 0.1/1.4/8.6/0.8/0.1 |
| 48 | 14/2 | 49 | 52 | 49 | 49 | 39 | generate | 35 | 54 | 15/16 | 1 | 8 | 2 | 0.2/1.3/9.2/10.3/0.1 |

## 破纪录链（每条都从初态重放）

- 第 35 轮：40 → **39**，来源 `generate`，候选 `r35-generate-14`
  - 计划与执行不同的位置 18/36，插入 0 次。
  - 原计划：0 10 32 32 22 16 17 18 33 5 23 34 19 35 20 24 25 11 33 6 36 12 37 21 7 26 34 8 35 13 31 9 36 14 37 15
  - 实际执行：0 10 32 22 16 17 18 33 32 5 23 34 19 35 20 11 24 25 33 6 12 21 36 37 7 34 8 35 13 26 31 9 36 14 37 15
- 最终 `best_trace.json`：J=39，逐步耗时见该文件。

## 一条真实的组合链

- 第 1 轮 槽位 8：组合 J=40，用 2 个片段，fec3b45ecf7821c2[0:3) + 0db5cdac3578616b[3:36)
  - 选交汇状态 `d029926f`（第 3 步）
  - 选片段 fec3b45ecf7821c2[0:3) 本段 0（闭合区间）
  - 选片段 0db5cdac3578616b[3:36) 本段 40（闭合区间）

## 每 8 轮的训练

| 块 | 轮 | 槽位 | 生成 | 组合 | 组大小 | 入训 | 单例 | 跳过 | 非零优势 | 审计中位 | 更新前版本 | 更新后版本 |
|---:|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|---|
| 1 | [1, 2, 3, 4, 5, 6, 7, 8] | 128 | 106 | 22 | [9, 13, 14, 15] | 106 | 0 | 0 | 106 | 0.0023 | f8f19696df1f5ddb83bac14c | 562296a73165ca47c0c79410 |
| 2 | [9, 10, 11, 12, 13, 14, 15, 16] | 128 | 113 | 15 | [12, 13, 14, 15, 16] | 113 | 0 | 0 | 113 | 0.0023 | 562296a73165ca47c0c79410 | 195b801cd78168b1d3396c63 |
| 3 | [17, 18, 19, 20, 21, 22, 23, 24] | 128 | 98 | 30 | [9, 10, 11, 12, 14, 15] | 98 | 0 | 0 | 98 | 0.0020 | 195b801cd78168b1d3396c63 | 289cecf90c352cc82a66288d |
| 4 | [25, 26, 27, 28, 29, 30, 31, 32] | 128 | 111 | 17 | [13, 14, 15] | 111 | 0 | 0 | 111 | 0.0022 | 289cecf90c352cc82a66288d | 2c190df36a1ebbdb851fc2c1 |
| 5 | [33, 34, 35, 36, 37, 38, 39, 40] | 128 | 106 | 22 | [11, 12, 13, 14, 15] | 106 | 0 | 0 | 106 | 0.0027 | 2c190df36a1ebbdb851fc2c1 | 39f6702111230b4cc5cc7f3b |
| 6 | [41, 42, 43, 44, 45, 46, 47, 48] | 128 | 108 | 20 | [11, 12, 13, 14, 16] | 108 | 0 | 0 | 108 | 0.0015 | 39f6702111230b4cc5cc7f3b | c648f33b77b68a2cd64b63c5 |

- 下一块首次采样所用的策略版本：none (last block of this run)

## 离线对照（运行结束后只读计算）

| 轮 | Agent 累计最低 | 已观察图最低 | 差值 |
|---:|---:|---:|---:|
| 0 | NA | 40 | NA |
| 4 | 40 | 40 | 0 |
| 8 | 40 | 40 | 0 |
| 12 | 40 | 40 | 0 |
| 16 | 40 | 40 | 0 |
| 20 | 40 | 40 | 0 |
| 24 | 40 | 40 | 0 |
| 28 | 40 | 40 | 0 |
| 32 | 40 | 40 | 0 |
| 36 | 39 | 39 | 0 |
| 40 | 39 | 39 | 0 |
| 44 | 39 | 39 | 0 |
| 48 | 39 | 39 | 0 |

该表只由事后报告读取；离线值不是本轮交付，也不参与停止。组合复用已观察的动作边，它可以拼出新的完整路线，但不产生新的物理边。

