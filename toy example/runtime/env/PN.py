import os
import numpy as np
import re
from Config import Config
import torch

class PN:
    def __init__(self, file_prefix=None):
        self.file_prefix = file_prefix
        self.init_file = os.path.join(Config.PN_FILES_DIR, f"{file_prefix}_init.txt")
        self.matrix_file = os.path.join(Config.PN_FILES_DIR, f"{file_prefix}_matrix.txt")

        self.N_P = 0
        self.N_T = 0
        self.N_P_R = 0
        self.MAX_TOK_PA = 0
        self.StartM = None
        self.GoalM = None
        self.operationTimes = None
        self.LPLUS = None
        self.LMINUS = None

        # self._load_data()
        self._cached_edge_index = None
        if self.file_prefix is not None:
            self.init_file = os.path.join(Config.PN_FILES_DIR, f"{file_prefix}_init.txt")
            self.matrix_file = os.path.join(Config.PN_FILES_DIR, f"{file_prefix}_matrix.txt")
            self._load_data()
            # Optional execution checkpoint. Keep StartM as the structural marking
            # used by feature extraction to identify resources and product families.
            self.execution_start = None
            checkpoint = os.path.join(Config.PN_FILES_DIR, f"{file_prefix}_state.npz")
            if os.path.isfile(checkpoint):
                with np.load(checkpoint, allow_pickle=False) as state:
                    m, r = state["marking"], state["remaining"]
                if m.shape != self.StartM.shape or r.shape != (self.N_P, self.MAX_TOK_PA):
                    raise ValueError(f"Incompatible timed marking: {checkpoint}")
                self.execution_start = (m, r)

    def save_to_files(self, output_dir: str, file_prefix: str):
        """
        将当前 PN 导出为 *_init.txt + *_matrix.txt（与 DQN 版本保持一致，便于复现/对齐）

        - init: 三行 [StartM, operationTimes, GoalM]
        - matrix: |T| 行，每行 |P| 个整数，表示关联矩阵（行=变迁, 列=库所）
          其中 val = LPLUS - LMINUS（若同时存在），否则为正/负权重
        """
        os.makedirs(output_dir, exist_ok=True)

        self.file_prefix = file_prefix
        self.init_file = os.path.join(output_dir, f"{file_prefix}_init.txt")
        self.matrix_file = os.path.join(output_dir, f"{file_prefix}_matrix.txt")

        def _fmt_number(val):
            f = float(val)
            if f.is_integer():
                return str(int(f))
            return f"{f:.6g}"

        # --- 写 init 文件 ---
        with open(self.init_file, "w") as f:
            f.write(" ".join(_fmt_number(v) for v in self.StartM) + "\n")
            f.write(" ".join(_fmt_number(v) for v in self.operationTimes) + "\n")
            f.write(" ".join(_fmt_number(v) for v in self.GoalM) + "\n")

        # --- 写 matrix 文件 ---
        with open(self.matrix_file, "w") as f:
            for t in range(int(self.N_T)):
                row_vals = []
                for p in range(int(self.N_P)):
                    plus = int(self.LPLUS[p, t]) if self.LPLUS is not None else 0
                    minus = int(self.LMINUS[p, t]) if self.LMINUS is not None else 0
                    if plus > 0 and minus > 0:
                        val = plus - minus
                    elif plus > 0:
                        val = plus
                    elif minus > 0:
                        val = -minus
                    else:
                        val = 0
                    row_vals.append(str(val))
                f.write(" ".join(row_vals) + "\n")
    def _load_data(self):
        # --- 读取 init 文件 ---
        try:
            with open(self.init_file, 'r') as f:
                lines = [line.strip() for line in f if line.strip()]
        except FileNotFoundError:
            raise FileNotFoundError(f"Cannot find {self.init_file}. Please check path.")

        # 第一行: StartM
        words = re.split(r'\s+', lines[0])
        self.N_P = len(words)
        self.StartM = np.array([int(w) for w in words], dtype=np.int32)

        # 第二行: Operation Times
        words = re.split(r'\s+', lines[1])
        self.operationTimes = np.array([int(w) for w in words], dtype=np.int32)

        # 第三行: GoalM
        words = re.split(r'\s+', lines[2])
        self.GoalM = np.array([int(w) for w in words], dtype=np.int32)

        # 自动计算 N_P_R 和 MAX_TOK_PA (C#逻辑复刻)
        maxTokP_R = 0
        maxTokP_Start = 0

        for i in range(self.N_P):
            if self.StartM[i] != 0 and self.GoalM[i] != 0 and self.StartM[i] == self.GoalM[i]:
                self.N_P_R += 1
                if maxTokP_R < self.StartM[i]:
                    maxTokP_R = self.StartM[i]
            elif self.StartM[i] != 0 and maxTokP_Start < self.StartM[i]:
                maxTokP_Start = self.StartM[i]

        self.MAX_TOK_PA = maxTokP_Start if maxTokP_Start <= maxTokP_R else maxTokP_R
        # 防止为0导致矩阵维度错误
        if self.MAX_TOK_PA == 0: self.MAX_TOK_PA = 1

        # --- 读取 matrix 文件 ---
        try:
            with open(self.matrix_file, 'r') as f:
                lines = [line.strip() for line in f if line.strip()]
        except FileNotFoundError:
            raise FileNotFoundError(f"Cannot find {self.matrix_file}")

        # 第一行通常是空行或者包含变迁数，C#逻辑是统计非空行数
        # 实际上 matrix.txt 格式是 |T| 行，每行 |P| 个数字
        # C#先读一遍统计 N_T
        self.N_T = len(lines)

        temp_matrix = np.zeros((self.N_T, self.N_P), dtype=np.int32)
        for i, line in enumerate(lines):
            words = re.split(r'\s+', line)
            temp_matrix[i, :] = [int(w) for w in words[:self.N_P]]

        # 生成 LPLUS 和 LMINUS (转置: 库所 x 变迁)
        self.LPLUS = np.zeros((self.N_P, self.N_T), dtype=np.int32)
        self.LMINUS = np.zeros((self.N_P, self.N_T), dtype=np.int32)

        for t in range(self.N_T):
            for p in range(self.N_P):
                val = temp_matrix[t, p]
                if val >= 1:
                    self.LPLUS[p, t] = val
                else:
                    self.LPLUS[p, t] = 0

                if val <= -1:
                    self.LMINUS[p, t] = -val
                else:
                    self.LMINUS[p, t] = 0

    def get_initial_state(self):
        if getattr(self, "execution_start", None) is not None:
            m, r = self.execution_start
            return m.copy(), r.copy()
        # StartR 所有元素初始化为 0
        StartR = np.zeros((self.N_P, self.MAX_TOK_PA), dtype=np.float32)
        return self.StartM.copy(), StartR.copy()

    def get_enabled_transitions(self, M):
        # M: 当前标识 shape (N_P,)
        # 返回: mask 数组 (N_T,), 1代表使能, 0代表不使能
        enabled = np.ones(self.N_T, dtype=np.int32)
        for t in range(self.N_T):
            for p in range(self.N_P):
                # 变迁使能条件: M(p) >= LMINUS(p, t)
                # C#逻辑: if (PNQL.LMINUS[i, j] != 0 && _M[i] < PNQL.LMINUS[i, j]) -> not enabled
                if self.LMINUS[p, t] > 0 and M[p] < self.LMINUS[p, t]:
                    enabled[t] = 0
                    break
        return enabled

    def step(self, M, R, t_idx):
        # 严格复刻 C# PNQLNode.GetSuccessors 中的状态转移逻辑

        # 1. 计算 Delt
        # _Delt = max{R(pi,k)} for pre-places of t_idx
        delt = 0.0
        for p in range(self.N_P):
            if self.LMINUS[p, t_idx] > 0 and self.operationTimes[p] > 0:
                # 对应 C#: if (_Delt < _R[x, _M[x] - 1])
                # 注意 M[p]-1 是因为数组下标0开始，且托肯按剩余时间非递增排列
                token_idx = M[p] - 1
                if token_idx >= 0 and token_idx < self.MAX_TOK_PA:
                    if delt < R[p, token_idx]:
                        delt = R[p, token_idx]

        # 2. 移除输入托肯 (MZ)
        MZ = np.copy(M)
        for p in range(self.N_P):
            if self.LMINUS[p, t_idx] > 0:
                MZ[p] = M[p] - self.LMINUS[p, t_idx]

        # 3. 添加输出托肯 (MF / New M)
        MF = np.copy(MZ)
        for p in range(self.N_P):
            if self.LPLUS[p, t_idx] > 0:
                MF[p] = MZ[p] + self.LPLUS[p, t_idx]

        # 4. 更新剩余时间矩阵 RZ (Subtract Delt)
        RZ = np.copy(R)
        RZ = RZ - delt
        RZ[RZ < 0] = 0  # ReLU

        # 5. 生成最终的 RF (New R)
        RF = np.copy(RZ)
        for p in range(self.N_P):
            if self.LPLUS[p, t_idx] > 0 and self.operationTimes[p] > 0:
                # 移位: All remaining token times move one step to right
                # C#: for (int j = PNQL.MAX_TOK_PA  - 1; j > 0; --j) _RF[n, j] = _RZ[n, j - 1];
                RF[p, 1:] = RZ[p, :-1]
                # 新托肯时间
                RF[p, 0] = self.operationTimes[p]
            else:
                # C#: for (int j = 0; j < PNQL.MAX_TOK_PA; ++j) _RF[n, j] = _RZ[n, j];
                # 已经在 np.copy(RZ) 中完成，无需额外操作，除非覆盖了上面
                pass

        return MF, RF, delt

    def is_goal(self, M, R):
        # C# IsSameStateM_R(GoalNode)
        # 1. Check M
        if not np.array_equal(M, self.GoalM):
            return False

        # 2. Check R (所有元素必须为0)
        # C#优化逻辑: if (_R[i, j] == 0 && aNode.R[i, j] == 0) break;
        # GoalR 全为0。所以只要当前R全为0即可。
        if np.any(R > 0):
            return False

        return True

    def is_deadlock(self, enabled_transitions):
        return np.sum(enabled_transitions) == 0

    def get_graph_structure(self):
        """
        构建图神经网络需要的静态拓扑结构 (edge_index)。
        [性能优化版] 使用 numpy 向量化操作代替 for 循环
        """
        # 1. 检查缓存
        if getattr(self, '_cached_edge_index', None) is not None:
            return self._cached_edge_index

        # 2. 向量化计算 (核心优化)
        # LMINUS (P -> T): LMINUS[p, t] > 0
        # np.nonzero 返回两个数组: (行索引数组, 列索引数组)
        p_idx_minus, t_idx_minus = np.nonzero(self.LMINUS)
        
        # 构建边: Source=P, Dest=T(偏移 N_P)
        src_minus = p_idx_minus
        dst_minus = t_idx_minus + self.N_P
        
        # LPLUS (T -> P): LPLUS[p, t] > 0
        # 注意 LPLUS 也是 (N_P, N_T) 的矩阵
        p_idx_plus, t_idx_plus = np.nonzero(self.LPLUS)
        
        # 构建边: Source=T(偏移 N_P), Dest=P
        src_plus = t_idx_plus + self.N_P
        dst_plus = p_idx_plus
        
        # 3. 合并所有边
        # 拼接数组
        all_src = np.concatenate([src_minus, src_plus])
        all_dst = np.concatenate([dst_minus, dst_plus])
        
        # 转换为 Tensor
        # 正确写法: 先在 Numpy 里堆叠成一个 (2, E) 的大数组
        edges_np = np.stack([all_src, all_dst], axis=0)
        edge_index = torch.tensor(edges_np, dtype=torch.long)
        
        # 4. 存入缓存
        self._cached_edge_index = edge_index
        
        return edge_index
    
    # def get_graph_structure(self):
        """
        构建图神经网络需要的静态拓扑结构 (edge_index)。
        返回: edge_index (Tensor [2, Num_Edges])
        """
        # 节点编号约定:
        # 0 ~ N_P-1 : 库所节点
        # N_P ~ N_P+N_T-1 : 变迁节点
        if self._cached_edge_index is not None:#增加缓存机制，防止频繁计算
            return self._cached_edge_index

        src_nodes = []
        dst_nodes = []

        # 1. 边: 库所 -> 变迁 (基于 LMINUS)
        # LMINUS[p, t] > 0 表示 p 是 t 的输入
        for p in range(self.N_P):
            for t in range(self.N_T):
                if self.LMINUS[p, t] > 0:
                    # 边: p -> (t + N_P)
                    src_nodes.append(p)
                    dst_nodes.append(t + self.N_P)

        # 2. 边: 变迁 -> 库所 (基于 LPLUS)
        # LPLUS[p, t] > 0 表示 p 是 t 的输出
        for t in range(self.N_T):
            for p in range(self.N_P):
                if self.LPLUS[p, t] > 0:
                    # 边: (t + N_P) -> p
                    src_nodes.append(t + self.N_P)
                    dst_nodes.append(p)

        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        self._cached_edge_index = edge_index  # 存入缓存
        return edge_index
