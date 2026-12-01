import os
import torch

class Config:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PN_FILES_DIR = os.path.join(BASE_DIR, "PNfiles")

    TRAINING_RESULT_DIR = os.path.join(BASE_DIR, "Training_result_04")
    TRAINING_MODELS_DIR = os.path.join(TRAINING_RESULT_DIR, "Models")
    EVAL_RESULT_DIR = os.path.join(BASE_DIR, "Eval_result_04")

    # 兼容旧接口（当前 PPO 训练主流程不依赖这两项）
    RESULT_DIR = os.path.join(BASE_DIR, "Results")
    MODEL_DIR = os.path.join(BASE_DIR, "Models")

    # --- 生成器参数 (保持不变) ---
    GEN_MIN_JOB = 2
    GEN_MAX_JOB = 3
    GEN_MIN_OP = 4 
    GEN_MAX_OP = 6 
    GEN_MIN_RES = 3  
    GEN_MAX_RES = 5 
    GEN_MIN_TIME = 1 
    GEN_MAX_TIME = 5 
    GEN_MIN_LOT = 1  
    GEN_MAX_LOT = 5 
    GEN_RATIO_ALT = 0.1 
    GEN_MIN_MULTI_R = 1 
    GEN_MAX_MULTI_R = 1 

    # 兼容旧接口（当前 PPO 训练主流程不依赖这项）
    CURRICULUM_SCHEDULE = [
        {
            "name": "L1",
            "n_job_range": (3, 4), "n_op_range": (5, 6), "n_res_range": (6, 8),
            "lot_range": (1, 5), "ratio_alt": 0.5, "hot_res_ratio": 0.0,
            "hot_res_weight": 2.0, "branch_prob": 0.2, "branch_depth_range": (2, 2),
            "res_capacity_range": (1, 2), "continuous_hold": False, "upgrade_threshold": 0.90
        },
        # {
        #     "name": "L2",
        #     "n_job_range": (5, 8), "n_op_range": (8, 10), "n_res_range": (4, 6),
        #     "lot_range": (2, 3), "ratio_alt": 0.2, "hot_res_ratio": 0.2,
        #     "hot_res_weight": 5.0, "branch_prob": 0.4, "branch_depth_range": (2, 3),
        #     "res_capacity_range": (1, 2), "continuous_hold": True, "upgrade_threshold": 0.85
        # },
        # {
        #     "name": "L3",
        #     "n_job_range": (3, 4), "n_op_range": (10, 15), "n_res_range": (5, 7),
        #     "lot_range": (3, 5), "ratio_alt": 0.3, "hot_res_ratio": 0.25,
        #     "hot_res_weight": 10.0, "branch_prob": 0.7, "branch_depth_range": (3, 5),
        #     "res_capacity_range": (1, 1), "continuous_hold": True, "upgrade_threshold": 1.1
        # }
    ]
    CURRICULUM_WINDOW_SIZE = 100
    EVAL_INTERVAL = 50 
    TRAIN_PN_LIST = ["ChenFig5_11","ChenFig5_22","ChenFig5_33","ChenFig5_44","ChenFig5_55","ChenFig6_111","ChenFig6_222","ChenFig6_333","ChenFig6_444",
                     "new4x3_1111","new4x3_2111", "new4x3_2211","new4x3_2222",
                     "Chen2011Big_11112", "Chen2011Big_22222", "Chen2011Big_33333"]

    # --- 训练模式（保持用'random_gen'） ---
    # 'random_gen': 每个 episode 随机生成 PN
    # 'gen_pool'  : 维护一个生成器 PN 池，每集从池里抽样，并按周期 refresh 一部分
    # 'fixed_pool': 从固定 PN 池中随机选（用于 sanity / 对照）
    # 'single_instance': 单 PN 训练（验证环境/网络可行）
    TRAIN_MODE = "random_gen"
    SINGLE_INSTANCE_PN = "Chen2011Big_11112"
    FIXED_PN_POOL = ["ChenFig6_111", "ChenFig6_222", "xiong98_2222"]

    # --- gen_pool 参数（PPO 版本） ---
    GEN_POOL_SIZE = None  # None => 自动推导；否则固定整数
    GEN_POOL_MIN_SIZE = 30
    GEN_POOL_MAX_SIZE = 120
    GEN_POOL_REFRESH_INTERVAL = 200
    GEN_POOL_REFRESH_RATIO = 0.20
    # 自动推导相关目标：
    # - 每张 PN 在被替换前，期望至少被抽到多少次（越大越“学得稳”，但越容易过拟合）
    GEN_POOL_TARGET_EPISODE_VISITS_PER_PN = 50
    # - 整个训练期间期望至少出现多少张 unique PN（越大越多样）
    GEN_POOL_TARGET_UNIQUE_PNS = 500
    # 导出（可选，默认关；打开后会把 pool PN 写到目录里便于复现）
    GEN_POOL_EXPORT = False
    GEN_POOL_EXPORT_DIR = os.path.join(TRAINING_RESULT_DIR, "GenPoolPNs")

    # --- 训练结束后的贪心评估（用于估计“最终策略上限”） ---
    # 说明：
    # - greedy=argmax + action_mask（不采样）更能反映“策略本体”的上限
    # - 随机 PN 评估建议固定 seed 并可选导出 PNfiles，保证可复现
    FINAL_EVAL_ENABLED = True
    # 训练结束时默认只评估随机 PN；如需额外在 PNfiles 基准集上跑一次（冗余但方便汇总），打开此开关
    FINAL_EVAL_BENCHMARK_ENABLED = False
    FINAL_EVAL_RANDOM_PN_NUM = 20
    FINAL_EVAL_RANDOM_SEED = 123
    FINAL_EVAL_RANDOM_EXPORT = False
    FINAL_EVAL_RANDOM_EXPORT_DIR = os.path.join(TRAINING_RESULT_DIR, "FinalEval_RandomPNs")

    # --- 训练记录落盘（便于后续单独画图/分析） ---
    SAVE_TRAIN_HISTORY_PT = True  # 额外保存一个 torch 序列化版本：Training_result/train_history.pt
    # --- 随机种子（可复现性）---
    SEED = 35
    # --- PPO 超参数 ---
    LEARNING_RATE = 5e-5
    # 更保守/更稳的 PPO 更新：减少对同一批 rollout 的重复拟合，增加每次更新的样本覆盖
    ROLLOUT_STEPS = 1024 
    PPO_BATCH_SIZE = 128 * 5 
    PPO_EPOCHS = 4
    CLIP_EPS_POLICY = 0.2
    CLIP_EPS_VALUE  = 500.0 * 0.01  # 举例：要按你的 return 尺度调
    # PPO 诊断/稳定性（建议开启）
    # - approx_kl: 近似 KL(old||new) 的均值；过大往往意味着一次更新走太远，容易“后期回退/崩塌”
    TARGET_KL = 0.02         # None/<=0 表示不启用 early-stop
    # KL_EARLY_STOP = False     # True: 当 approx_kl 超过 TARGET_KL 时提前结束本次 update 的后续 epoch
    GAMMA = 0.99
    GAE_LAMBDA = 0.95
    # Entropy 系数：支持“固定/线性退火”与“自适应”两种模式
    # - 固定/退火：按 ENTROPY_COEF, ENTROPY_COEF_MIN, ENTROPY_ANNEAL_UPDATES 在线性退火
    # - 自适应：若 ADAPTIVE_ENTROPY=True，则在 Agent 内用 log_alpha 更新，使平均熵靠近 TARGET_ENTROPY
    ENTROPY_COEF = 0.01           # 固定 / 退火模式下的初始值
    ENTROPY_COEF_MIN = 0.01      # 熵系数下界（自适应模式中也会用到）
    ENTROPY_ANNEAL_UPDATES = 0    # 退火所需 PPO update 次数（0 表示不退火）

    # 自适应 entropy 设置（可选）
    ADAPTIVE_ENTROPY = False      # 开启后，忽略线性退火，由 Agent 内 log_alpha 控制
    ENTROPY_COEF_INIT = 0.01      # 自适应模式下 alpha 的初始值
    ENTROPY_LR = 1e-3             # log_alpha 的学习率
    TARGET_ENTROPY = 1.0          # 目标平均熵（nats，针对单个 Categorical 分布），大约为 log(期望 enabled actions 数) 的 40%~70%

    VALUE_LOSS_COEF = 0.001
    MAX_GRAD_NORM = 0.5
    EPISODES = 5000
    MAX_STEPS_PER_EPISODE = 500 

    # ================================================================
    # 观测表示（与 PN_GAT_DQN 对齐：dynamic_state + static context）
    # ------------------------------------------------
    # state = (dynamic_state, context), action_mask
    # - dynamic_state: [M_padded, R_padded_flat, PlaceMask]
    # - context: StartM/GoalM/OpTimes + LMINUS/LPLUS + t_exists
    # ================================================================

    # 为了覆盖课程生成器在训练阶段可能产生的更大 PN，这里略放宽上限
    MAX_PLACES = 70
    MAX_TOKENS_PER_PLACE = 5
    MAX_TRANSITIONS = 80
    PAD_VALUE = -1.0

    DYNAMIC_STATE_DIM = MAX_PLACES + MAX_PLACES * MAX_TOKENS_PER_PLACE + MAX_PLACES

    CONTEXT_PLACE_DIM = MAX_PLACES * 3  # StartM/GoalM/OpTimes
    CONTEXT_STRUCT_DIM = 2 * (MAX_PLACES * MAX_TRANSITIONS)  # LMINUS/LPLUS
    CONTEXT_DIM = CONTEXT_PLACE_DIM + CONTEXT_STRUCT_DIM

    # ================================================================
    # Transition-Conditioned Actor-Critic (PPO) 网络参数
    # ------------------------------------------------
    # 结构聚合使用 LMINUS/LPLUS（bipartite message passing），无需 torch_geometric
    # ================================================================

    # 两种网络可选：
    # - "mlp": 与 PN_GAT_DQN 的 TCQ 思路一致（固定结构聚合 + MLP 打分）
    # - "gat": 引入 attention（动态邻居加权），保留“按 transition 打分”的动作语义一致性
    AC_NET_TYPE = "gat"  # "mlp" | "gat"

    AC_PLACE_EMB_DIM = 160
    AC_HIDDEN_DIM = 256
    # 适当的 dropout 通常能改善跨随机 PN 的泛化（尤其是 random_gen / gen_pool 刷新场景）
    AC_DROPOUT = 0.0

    # --- GAT (dense, no-PyG) 参数 ---
    # 适当加深：让信息在 place<->transition 上多传播一次，更容易学到“多步后果/死锁链条”
    GAT_NUM_LAYERS = 3
    GAT_NUM_HEADS = 5
    GAT_HEAD_DIM = 32  # heads*head_dim 应等于 AC_PLACE_EMB_DIM
    GAT_FF_HIDDEN = 256
    GAT_DROPOUT = 0.0
    GAT_EDGE_BETA_INIT = 0.1  # attention score 的边权重 bias 初值

    REWARD_DEADLOCK = -500.0
    REWARD_SUCCESS_BONUS = 100.0
    # 线性缩放奖励（不改变“死锁 vs 正常步耗时”的相对比例，只缩小数值范围，利于 critic/数值稳定）
    REWARD_SCALE = 0.01 

    # --- 绘图参数 ---
    PLOT_DPI = 300
    FONT_FAMILY = 'DejaVu Sans'
    FONT_SIZE_TITLE = 16
    FONT_SIZE_LABEL = 12
    FONT_SIZE_LEGEND = 10
    LINE_WIDTH = 2

    # ================================================================
    # LLM Critic 增强 (Frozen Llama2-7b 串行插入 Critic 路径)
    # ----------------------------------------------------------------
    # 方案：Actor 不动，Critic 在 global_emb -> value_head 之间串入
    #   LLM 组件，生成 delta_global，最终：
    #   enhanced_global = LN(global_emb + beta * delta_global)
    #   values = value_head(enhanced_global)
    # ================================================================
    # Llama2-7b 权重目录（服务器路径）
    LLM_MODEL_PATH = "/root/autodl-tmp/model/Llama-2-7b"
    # 是否启用 LLM Critic 增强（False 时退回原始 Critic，不需要 transformers）
    USE_LLM_CRITIC = True
    # Resampler 可学习 query 数量 Nq（压缩 place_emb 成定长 token 序列）
    LLM_CRITIC_NQ = 8
    # critic_scale (beta) 初始值（残差门控，初始化小以稳定训练早期）
    LLM_CRITIC_BETA_INIT = 0.1
    # Projector 学习率相对于原 PPO 学习率的倍数（新模块随机初始化，需要更快收敛）
    LLM_PROJECTOR_LR_SCALE = 3.0

    # ================================================================
    # LoRA 微调 LLM 配置（USE_LLM_CRITIC=True 时生效）
    # ----------------------------------------------------------------
    # 将原来"冻结 LLM"改为"LoRA 微调"：只训练插入的低秩矩阵，
    # 其余 LLM 参数仍然冻结，显存/计算开销极小。
    # ================================================================
    # LoRA 秩（越大表达能力越强，但显存更多；建议 4~16）
    LLM_LORA_R = 24
    # LoRA 缩放系数（通常设为 2*r 或 r；影响 LoRA 更新幅度）
    LLM_LORA_ALPHA = 48
    # LoRA dropout（0.0 表示不用；小样本场景可适当增大到 0.05~0.1）
    LLM_LORA_DROPOUT = 0.1
    # 注入 LoRA 的目标模块名称（Llama2 中 attention 的 Q/V 投影是最常用目标）
    LLM_LORA_TARGET_MODULES = ["q_proj", "v_proj"]
    # LoRA 参数相对于原 PPO 学习率的倍数
    # LoRA 参数量少，收敛慢，建议给比 projector 更高的倍率
    LLM_LORA_LR_SCALE = 2.0