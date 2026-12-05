# 回放消融（`--replay routes|tree|none`）

这份文件只讲一件事：同一套循环怎么换成不同的历史检索机制，以及为什么这样换出来的
差异是可归因的。它对应 `lab/dynamic_replay.py`、`lab/agent_proposal.py` 里的
`_retrieve_tree` / `_replay_candidates`，以及两份 CPU 验收脚本。

## 三个臂

| 臂 | 一轮开始时看什么 | 落成候选的方式 |
|---|---|---|
| `routes` | 按轮次分桶的路线目录 → 读少量材料 → 选交汇点做组合搜索 | GENERATE 写完整序列；COMPOSE 用片段指针拼装 |
| `tree` | 可寻址前缀树的目录页（每页 `--replay-page` 条），模型选地址、选 `branch`/`state` 模式、选检查预算 | GENERATE / COMPOSE 同上；另外把模型选中的后缀作为复用候选真正执行一遍 |
| `none` | 不看历史 | 只有 GENERATE / COMPOSE |

三个臂共用同一套：16 个槽位、每槽 GENERATE/COMPOSE 的模式选择、组合指针菜单、
按槽位顺序结算、每 `--update-every` 轮的 plan-token GRPO 更新。差异只有配置里的
`replay` 一个字段，`tools/check_replay_backend.py` 的①就是在断言这一点。

## 为什么 `tree` 不是"把树接上去"

论文 §3.2 的主张是分工，而不是结构：

1. **程序维护索引、执行预算。** 每次被验证的执行为插入前缀树，每个节点存精确时序
   状态 `(marking, R 的原始字节)`、累计时钟 `g`、该节点子树里最便宜的完工时间。
   目录页只给簿记量（深度、时钟、还差几步、子树最优、后继数、访问次数），不给排序
   推荐。条目数超过一页时用翻页遍历，`non_terminal()` 的并集等于全部可寻址前缀。
2. **模型决定查什么、复用哪个。** 模型给地址、模式、预算，再从返回的记录里点名要
   复用的后缀。`inspected` 记的是扫描过的候选数（含被拒绝的），因为模型付的是扫描
   的钱。
3. **Petri 网判定复用是否成立。** 候选被执行之后才比较：前缀必须真的走完、走完
   所在时序状态必须与锚点**精确相等**（同标记但时钟不同会被拒绝），接下来的动作
   必须就是记录的后缀。三项都成立才算复用。

三个阶段分开计数，所以"读了但没执行"永远不会被算成复用。`replay_decision` 表按
`executed / prefix_matched / state_matched / suffix_matched / verified` 分别存。

## 跑法

```bash
# 已发表结果所用的臂（默认值，行为与之前完全一致）
python rss/cli/run_rss.py --instance xiong98_2121 --out runs/arm_routes --init-ckpt <adapter>

# 加入动态回放
python rss/cli/run_rss.py --instance xiong98_2121 --out runs/arm_tree \
    --init-ckpt <adapter> --replay tree

# 对照：完全不看历史
python rss/cli/run_rss.py --instance xiong98_2121 --out runs/arm_none \
    --init-ckpt <adapter> --replay none
```

整批实例用：

```bash
REPLAY=routes ./tools/fleet_2026_12_01.sh     # 已发表的臂
REPLAY=tree   ./tools/fleet_2026_12_01.sh     # 输出写到 <实例>__tree，不覆盖已有结果
REPLAY=none   ./tools/fleet_2026_12_01.sh
```

`tree` 臂的旋钮：`--replay-page`（目录每页条数）、`--replay-budget-cap`（单次查询
最多返回几条）、`--replay-max-reuse`（每轮执行的复用候选上限）、
`--replay-node-budget`（树容量，剪枝不碰当前最优路径）、
`--replay-no-cross-prefix`（只允许复用本前缀自己的记录续接，用于再切一刀）。

## 怎么读结果

- `report.md` 头部写明本轮是哪个臂，以及查询次数、展示/扫描条数、模板选中数与
  执行后核验成立/不成立的个数。
- `report.md` 的「复用记录」表逐条列出每次复用：前缀长度、后缀长度、记录估计、
  是否跨前缀、四个判定位、实测工期和失败原因。
- `record.sqlite` 的 `replay_decision` 表保存同样的字段，`round.metrics_json` 的
  `replay` 块保存每轮的余额（`addressable / pages / inspected / shown / budget /
  templates / outcomes / undecided`）。
- `runs/<out>/record_config.json` 保存整套配置，任何两臂之间的差异都可以从这里
  直接 diff 出来。

## 两条不能含糊的边界

- **复用候选是候选，不是结论。** 它和采样出来的方案一样进入结算，可以刷新纪录；
  但它没有逐 token 的模型概率，所以 `training_protocol=reuse_refs`、`logq=None`，
  永远不会进入 plan-token 更新。`check_replay_backend.py` 的②在断言这一点。
- **"核验成立"是执行结果。** 被遮蔽器重排过的候选会显示为不成立，这不算 bug，
  正是这张表存在的意义；反过来，一个仍然可执行的重排是另一种合法顺序，不会被判成
  失败复用。

## 自检

```bash
python tools/check_dynamic_replay.py   # 控制器本身：可寻址、预算、拒绝、精确状态、跨前缀
python tools/check_replay_backend.py   # 三个臂接到循环里之后：是否真的查、真的复用、真的核验
```

两份都是纯 CPU、无模型，改完回放相关的代码先跑这两份。
