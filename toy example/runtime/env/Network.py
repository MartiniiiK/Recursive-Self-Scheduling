import torch
import torch.nn as nn
import math
from typing import Optional, Dict, Tuple
from Config import Config


def _masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """
    x:    [B, ..., D]
    mask: [B, ...] or [B, ..., 1]
    """
    if mask.dim() == x.dim() - 1:
        mask = mask.unsqueeze(-1)
    mask = mask.to(dtype=x.dtype)
    denom = mask.sum(dim=dim, keepdim=False).clamp_min(1.0)
    num = (x * mask).sum(dim=dim, keepdim=False)
    return num / denom


# ================================================================
# LLM Critic 模块（仅在 USE_LLM_CRITIC=True 时被实例化）
# ================================================================

class CriticStateToLlamaProjector(nn.Module):
    """
    模块 2：将 PN 状态 (place_emb, global_emb) 压缩成 Llama 可以接受的 inputs_embeds。

    结构（Query Resampler + Linear）：
    1. Nq 个 learnable query 对 place_emb 做 masked cross-attention -> state_tokens [B,Nq,E]
    2. global_emb 投影为 global_token [B,1,E]
    3. 拼接 -> [B,Nq+1,E]
    4. 线性映射到 Llama hidden size H_llm

    输入:
        place_emb  [B,P,E]
        global_emb [B,E]
        place_mask [B,P]   1=valid, 0=padding
    输出:
        inputs_embeds      [B,Nq+1,H_llm]
        state_token_span = (0, Nq+1)
    """

    def __init__(self, emb_dim: int, h_llm: int, nq: int = 8, num_heads: int = 4):
        super().__init__()
        self.nq = nq
        self.h_llm = h_llm

        # Nq 个 learnable query token
        self.queries = nn.Parameter(torch.randn(1, nq, emb_dim) * 0.02)

        # Cross-attention resampler（query=learnable, key/value=place_emb）
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=emb_dim,
            num_heads=num_heads,
            batch_first=True,
            kdim=emb_dim,
            vdim=emb_dim,
        )
        self.ln_q = nn.LayerNorm(emb_dim)
        self.ln_kv = nn.LayerNorm(emb_dim)

        # Global token 投影
        self.global_proj = nn.Linear(emb_dim, emb_dim)

        # 映射到 LLM hidden size
        self.to_llm = nn.Linear(emb_dim, h_llm)

    def forward(
        self,
        place_emb: torch.Tensor,   # [B,P,E]
        global_emb: torch.Tensor,  # [B,E]
        place_mask: torch.Tensor,  # [B,P]  1=valid, 0=padding
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        B = place_emb.shape[0]
        nq = self.nq

        # Cross-attention resampler：learnable queries attend over place_emb
        queries = self.queries.expand(B, -1, -1)              # [B,Nq,E]
        queries = self.ln_q(queries)
        keys_vals = self.ln_kv(place_emb)                     # [B,P,E]

        # key_padding_mask: True = ignore（place_mask==0 的位置为 padding）
        key_padding_mask = (place_mask == 0)                  # [B,P] bool

        state_tokens, _ = self.cross_attn(
            query=queries,
            key=keys_vals,
            value=keys_vals,
            key_padding_mask=key_padding_mask,
        )  # [B,Nq,E]

        # Global token
        global_token = self.global_proj(global_emb).unsqueeze(1)  # [B,1,E]

        # 拼接并映射到 LLM 空间
        combined = torch.cat([state_tokens, global_token], dim=1)  # [B,Nq+1,E]
        inputs_embeds = self.to_llm(combined)                       # [B,Nq+1,H_llm]

        return inputs_embeds, (0, nq + 1)


class LoraLlamaAdapter(nn.Module):
    """
    模块 3：带 LoRA 微调的 Llama2-7b。

    - 基础 LLM 参数全部冻结（requires_grad=False）。
    - 通过 peft 库在目标 attention 模块上插入低秩矩阵（LoRA）。
    - LoRA 参数（lora_A / lora_B）requires_grad=True，进入优化器。
    - 基础 LLM 始终保持 eval 模式，LoRA 模块跟随网络 train/eval 切换。
    - 输入 float32 inputs_embeds，内部转 bfloat16，输出转回 float32。
    """

    def __init__(self, model_path: str):
        super().__init__()
        try:
            from transformers import LlamaModel
            from peft import get_peft_model, LoraConfig, TaskType

            r = int(getattr(Config, "LLM_LORA_R", 8))
            lora_alpha = int(getattr(Config, "LLM_LORA_ALPHA", 16))
            lora_dropout = float(getattr(Config, "LLM_LORA_DROPOUT", 0.05))
            target_modules = list(getattr(Config, "LLM_LORA_TARGET_MODULES", ["q_proj", "v_proj"]))

            print(f"[LoraLlamaAdapter] 正在从 {model_path} 加载 Llama2-7b ...")
            base_model = LlamaModel.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )
            # 冻结基础模型全部参数
            for param in base_model.parameters():
                param.requires_grad = False

            # 注入 LoRA：TaskType.FEATURE_EXTRACTION 对应 encoder-only 场景
            lora_config = LoraConfig(
                r=r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=target_modules,
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.llm = get_peft_model(base_model, lora_config)
            # 基础 LLM 始终 eval，LoRA 模块跟随外部 train/eval
            self.llm.base_model.model.eval()

            self._h_llm = self.llm.config.hidden_size
            n_trainable = sum(p.numel() for p in self.llm.parameters() if p.requires_grad)
            n_total = sum(p.numel() for p in self.llm.parameters())
            print(
                f"[LoraLlamaAdapter] 加载完成。hidden_size={self._h_llm}，"
                f"LoRA 可训练参数: {n_trainable:,} / {n_total:,} "
                f"({100*n_trainable/n_total:.3f}%)"
            )
        except Exception as e:
            raise RuntimeError(
                f"[LoraLlamaAdapter] 无法加载 Llama 模型（路径: {model_path}）: {e}"
            )

    @property
    def hidden_size(self) -> int:
        return self._h_llm

    def lora_parameters(self):
        """返回所有 LoRA 可训练参数（供优化器分组使用）。"""
        return [p for p in self.llm.parameters() if p.requires_grad]

    def train(self, mode: bool = True):
        """覆盖 train()：基础 LLM 始终 eval，LoRA 模块跟随 mode。"""
        super().train(mode)
        # 基础权重（非 LoRA）强制保持 eval
        self.llm.base_model.model.eval()
        return self

    def forward(
        self,
        inputs_embeds: torch.Tensor,   # [B,L,H_llm]  float32
        attention_mask: torch.Tensor,  # [B,L]
    ) -> torch.Tensor:
        """
        返回 last_hidden_state [B,L,H_llm]（float32）。
        梯度通过 LoRA 参数反向传播；同时也传播到 inputs_embeds 以训练 pre_proj。
        """
        llm_dtype = next(self.llm.parameters()).dtype
        inputs_half = inputs_embeds.to(dtype=llm_dtype)

        out = self.llm(
            inputs_embeds=inputs_half,
            attention_mask=attention_mask,
            output_hidden_states=False,
            return_dict=True,
        )
        return out.last_hidden_state.to(dtype=inputs_embeds.dtype)


class LlamaToCriticProjector(nn.Module):
    """
    模块 4：将 LLM hidden states 投回 Critic 的任务空间。

    结构（Attention Pooling + 2-layer MLP）：
    1. 从 last_hidden_state 截取状态 token 对应部分 [B,L_state,H_llm]
    2. learnable query 做 attention pooling -> pooled [B,H_llm]
    3. 2层 MLP 映射到 [B,E]

    输入:  state_hidden [B,L_state,H_llm]
    输出:  delta_global [B,E]
    """

    def __init__(self, h_llm: int, emb_dim: int):
        super().__init__()

        # Attention pooling query
        self.pool_query = nn.Parameter(torch.randn(1, 1, h_llm) * 0.02)

        # 2层 MLP：H_llm -> 4E -> E
        self.mlp = nn.Sequential(
            nn.Linear(h_llm, 4 * emb_dim),
            nn.LayerNorm(4 * emb_dim),
            nn.GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, state_hidden: torch.Tensor) -> torch.Tensor:
        """
        state_hidden: [B,L_state,H_llm]
        Returns: delta_global [B,E]
        """
        B = state_hidden.shape[0]
        query = self.pool_query.expand(B, -1, -1)                       # [B,1,H_llm]
        scores = torch.bmm(query, state_hidden.transpose(1, 2))         # [B,1,L_state]
        attn = torch.softmax(scores, dim=-1)
        pooled = torch.bmm(attn, state_hidden).squeeze(1)               # [B,H_llm]
        return self.mlp(pooled)                                          # [B,E]


# ================================================================
# 原始 MLP Actor-Critic（保持不变）
# ================================================================

class TransitionConditionedActorCriticNetwork(nn.Module):
    """
    PPO Actor-Critic：对每个 Transition 输出一个 logit（transition-conditioned），同时输出全局 V(s)。

    输入与 Environment 对齐：
    - dyn_state: [B, DYNAMIC_STATE_DIM] = [M_padded, R_flat, PlaceMask]
    - ctx(dict):
        start_m/goal_m/op_times: [B,P]
        lminus/lplus:            [B,P,T]
        t_exists:                [B,T]
    - action_mask(optional):    [B,T] (1=enabled, 0=disabled/padding)
    """

    def __init__(self):
        super().__init__()

        self.P = int(Config.MAX_PLACES)
        self.T = int(Config.MAX_TRANSITIONS)
        self.K = int(Config.MAX_TOKENS_PER_PLACE)

        # place feature: [M, R(0..K-1), StartM, GoalM, OpTimes, Type(4)]
        self.place_in_dim = 1 + self.K + 3 + 4

        self.place_emb_dim = int(getattr(Config, "AC_PLACE_EMB_DIM", 128))
        hidden = int(getattr(Config, "AC_HIDDEN_DIM", 256))
        dropout = float(getattr(Config, "AC_DROPOUT", 0.0))

        def mlp(in_dim: int, out_dim: int, hidden_dim: int, n_layers: int = 2):
            layers = []
            d = in_dim
            for _ in range(max(1, int(n_layers)) - 1):
                layers.append(nn.Linear(d, hidden_dim))
                layers.append(nn.LayerNorm(hidden_dim))
                layers.append(nn.GELU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                d = hidden_dim
            layers.append(nn.Linear(d, out_dim))
            return nn.Sequential(*layers)

        self.place_encoder = nn.Sequential(
            nn.Linear(self.place_in_dim, self.place_emb_dim),
            nn.LayerNorm(self.place_emb_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(self.place_emb_dim, self.place_emb_dim),
            nn.LayerNorm(self.place_emb_dim),
            nn.GELU(),
        )

        trans_in_dim = self.place_emb_dim * 3  # pre + post + global
        self.actor_mlp = mlp(trans_in_dim, 1, hidden, n_layers=3)
        self.value_mlp = mlp(self.place_emb_dim, 1, hidden, n_layers=2)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        dyn_state: torch.Tensor,
        ctx: Dict[str, torch.Tensor],
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if dyn_state.dim() == 1:
            dyn_state = dyn_state.unsqueeze(0)

        B = dyn_state.shape[0]
        P, T, K = self.P, self.T, self.K

        # -------------------------
        # 1) Parse dynamic state
        # -------------------------
        m = dyn_state[:, 0:P]  # [B,P]
        r_flat = dyn_state[:, P : P + P * K]  # [B,P*K]
        r = r_flat.view(B, P, K)  # [B,P,K]
        place_mask = dyn_state[:, P + P * K : P + P * K + P]  # [B,P] 0/1

        # -------------------------
        # 2) Context
        # -------------------------
        start_m = ctx["start_m"]
        goal_m = ctx["goal_m"]
        op_times = ctx["op_times"]
        lminus = ctx["lminus"]  # [B,P,T]
        lplus = ctx["lplus"]    # [B,P,T]
        t_exists = ctx["t_exists"]  # [B,T]

        # -------------------------
        # 3) Place features (semantic alignment)
        # -------------------------
        is_res = ((start_m > 0) & (goal_m > 0) & (start_m == goal_m)).to(m.dtype)
        is_start = ((start_m > 0) & (goal_m == 0)).to(m.dtype)
        is_end = ((start_m == 0) & (goal_m > 0)).to(m.dtype)
        is_op = (op_times > 0).to(m.dtype)
        type_oh = torch.stack([is_res, is_start, is_end, is_op], dim=-1)  # [B,P,4]

        place_feat = torch.cat(
            [
                m.unsqueeze(-1),             # [B,P,1]
                r,                           # [B,P,K]
                start_m.unsqueeze(-1),       # [B,P,1]
                goal_m.unsqueeze(-1),        # [B,P,1]
                op_times.unsqueeze(-1),      # [B,P,1]
                type_oh,                     # [B,P,4]
            ],
            dim=-1,
        )  # [B,P,1+K+3+4]

        # zero-out padded places
        place_feat = place_feat * place_mask.unsqueeze(-1)

        place_emb = self.place_encoder(place_feat)  # [B,P,E]

        # -------------------------
        # 4) Aggregate to transitions via incidence matrices
        # -------------------------
        lminus_t = lminus.transpose(1, 2)  # [B,T,P]
        lplus_t = lplus.transpose(1, 2)    # [B,T,P]
        pre_count = lminus_t.sum(dim=-1, keepdim=True).clamp_min(1.0)  # [B,T,1]
        post_count = lplus_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pre_emb = torch.bmm(lminus_t, place_emb) / pre_count   # [B,T,E]
        post_emb = torch.bmm(lplus_t, place_emb) / post_count   # [B,T,E]

        global_emb = _masked_mean(place_emb, place_mask, dim=1)  # [B,E]
        global_expand = global_emb.unsqueeze(1).expand(-1, T, -1)  # [B,T,E]

        trans_feat = torch.cat([pre_emb, post_emb, global_expand], dim=-1)  # [B,T,3E]

        # -------------------------
        # 5) Actor logits + Critic value
        # -------------------------
        logits = self.actor_mlp(trans_feat).squeeze(-1)  # [B,T]
        logits = logits.masked_fill(t_exists <= 0, -1e9)
        if action_mask is not None:
            logits = logits.masked_fill(action_mask <= 0, -1e9)

        values = self.value_mlp(global_emb).squeeze(-1)  # [B]
        return logits, values


class _DenseBipartiteGATUpdate(nn.Module):
    """
    Dense 版 bipartite GAT 更新（不依赖 PyG）：
    给定 query 节点与 key/value 节点，按两种关系(pre/post)分别做多头注意力聚合，再融合更新 query 表示。

    - 支持 edge_mask: [B, Nq, Nk]
    - 支持 edge_weight: [B, Nq, Nk]（用于 score bias）
    - 支持 query_exists: [B, Nq]（padding 节点不更新）
    """

    def __init__(
        self,
        emb_dim: int,
        num_heads: int,
        head_dim: int,
        ff_hidden: int,
        dropout: float,
        edge_beta_init: float,
    ):
        super().__init__()

        self.emb_dim = int(emb_dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.scale = 1.0 / math.sqrt(max(1.0, float(self.head_dim)))

        proj_dim = self.num_heads * self.head_dim

        # query projection
        self.q_proj = nn.Linear(self.emb_dim, proj_dim, bias=False)

        # relation-specific key/value projections
        self.k_pre = nn.Linear(self.emb_dim, proj_dim, bias=False)
        self.v_pre = nn.Linear(self.emb_dim, proj_dim, bias=False)
        self.k_post = nn.Linear(self.emb_dim, proj_dim, bias=False)
        self.v_post = nn.Linear(self.emb_dim, proj_dim, bias=False)

        # fuse (pre||post) heads back to emb_dim
        self.out_proj = nn.Linear(2 * proj_dim, self.emb_dim, bias=True)

        # edge weight bias strength (per head)
        self.edge_beta_pre = nn.Parameter(torch.ones(self.num_heads) * float(edge_beta_init))
        self.edge_beta_post = nn.Parameter(torch.ones(self.num_heads) * float(edge_beta_init))

        self.dropout = nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity()
        self.ln1 = nn.LayerNorm(self.emb_dim)

        self.ff = nn.Sequential(
            nn.Linear(self.emb_dim, int(ff_hidden)),
            nn.GELU(),
            nn.Dropout(float(dropout)) if float(dropout) > 0 else nn.Identity(),
            nn.Linear(int(ff_hidden), self.emb_dim),
        )
        self.ln2 = nn.LayerNorm(self.emb_dim)

    def _attend(
        self,
        q: torch.Tensor,  # [B,Nq,H,D]
        k: torch.Tensor,  # [B,Nk,H,D]
        v: torch.Tensor,  # [B,Nk,H,D]
        edge_mask: torch.Tensor,  # [B,Nq,Nk] bool
        edge_weight: torch.Tensor,  # [B,Nq,Nk] float
        edge_beta: torch.Tensor,  # [H]
    ) -> torch.Tensor:
        # scores: [B,H,Nq,Nk]
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * self.scale

        if edge_weight is not None:
            w = torch.clamp(edge_weight, min=0.0)
            bias = torch.log1p(w).unsqueeze(1)  # [B,1,Nq,Nk]
            scores = scores + edge_beta.view(1, -1, 1, 1) * bias

        # mask edges
        scores = scores.masked_fill(~edge_mask.unsqueeze(1), -1e9)

        attn = torch.softmax(scores, dim=-1)
        # safety: 若某行全 mask，则 softmax(-1e9,...)->均匀，乘 mask 后为 0，避免 NaN
        attn = attn * edge_mask.unsqueeze(1).to(dtype=attn.dtype)
        attn = self.dropout(attn)

        msg = torch.einsum("bhqk,bkhd->bqhd", attn, v)  # [B,Nq,H,D]
        return msg

    def forward(
        self,
        query_emb: torch.Tensor,  # [B,Nq,E]
        key_emb: torch.Tensor,  # [B,Nk,E]
        mask_pre: torch.Tensor,  # [B,Nq,Nk] bool
        w_pre: torch.Tensor,  # [B,Nq,Nk]
        mask_post: torch.Tensor,  # [B,Nq,Nk] bool
        w_post: torch.Tensor,  # [B,Nq,Nk]
        query_exists: Optional[torch.Tensor],  # [B,Nq] float
    ) -> torch.Tensor:
        B, Nq, _ = query_emb.shape
        Nk = key_emb.shape[1]
        H, D = self.num_heads, self.head_dim

        q = self.q_proj(query_emb).view(B, Nq, H, D)
        k_pre = self.k_pre(key_emb).view(B, Nk, H, D)
        v_pre = self.v_pre(key_emb).view(B, Nk, H, D)
        k_post = self.k_post(key_emb).view(B, Nk, H, D)
        v_post = self.v_post(key_emb).view(B, Nk, H, D)

        msg_pre = self._attend(q, k_pre, v_pre, mask_pre, w_pre, self.edge_beta_pre)
        msg_post = self._attend(q, k_post, v_post, mask_post, w_post, self.edge_beta_post)

        msg = torch.cat([msg_pre, msg_post], dim=-1).reshape(B, Nq, 2 * H * D)
        delta = self.out_proj(msg)  # [B,Nq,E]

        if query_exists is not None:
            delta = delta * query_exists.unsqueeze(-1)

        x = self.ln1(query_emb + self.dropout(delta))
        ff = self.ff(x)
        if query_exists is not None:
            ff = ff * query_exists.unsqueeze(-1)
        x = self.ln2(x + self.dropout(ff))
        return x


class TransitionConditionedActorCriticGATNetwork(nn.Module):
    """
    引入 attention 的 GAT 版 Actor-Critic（不依赖 PyG）：
    - place encoder 得到 place_emb
    - 初始化 trans_emb（用一次粗聚合）
    - 多层 bipartite GAT block：place<->transition 双向更新
    - 输出 per-transition logits 与全局 value

    当 Config.USE_LLM_CRITIC=True 时，Critic 路径升级为：
      global_emb -> CriticStateToLlamaProjector -> LoRA 微调 Llama2-7b
        -> LlamaToCriticProjector -> delta_global
        -> enhanced_global = LN(global_emb + beta * delta_global)
        -> value_head(enhanced_global) -> values
    Actor 路径完全不变。
    """

    def __init__(self):
        super().__init__()

        self.P = int(Config.MAX_PLACES)
        self.T = int(Config.MAX_TRANSITIONS)
        self.K = int(Config.MAX_TOKENS_PER_PLACE)

        self.place_in_dim = 1 + self.K + 3 + 4
        self.emb_dim = int(getattr(Config, "AC_PLACE_EMB_DIM", 128))
        hidden = int(getattr(Config, "AC_HIDDEN_DIM", 256))
        dropout = float(getattr(Config, "AC_DROPOUT", 0.0))

        heads = int(getattr(Config, "GAT_NUM_HEADS", 4))
        head_dim = int(getattr(Config, "GAT_HEAD_DIM", 32))
        layers = int(getattr(Config, "GAT_NUM_LAYERS", 2))
        ff_hidden = int(getattr(Config, "GAT_FF_HIDDEN", hidden))
        gat_dropout = float(getattr(Config, "GAT_DROPOUT", dropout))
        beta_init = float(getattr(Config, "GAT_EDGE_BETA_INIT", 0.1))

        if heads * head_dim != self.emb_dim:
            raise ValueError(
                f"GAT config mismatch: GAT_NUM_HEADS({heads})*GAT_HEAD_DIM({head_dim}) "
                f"must equal AC_PLACE_EMB_DIM({self.emb_dim})."
            )

        def mlp(in_dim: int, out_dim: int, hidden_dim: int, n_layers: int = 2):
            layers_ = []
            d = in_dim
            for _ in range(max(1, int(n_layers)) - 1):
                layers_.append(nn.Linear(d, hidden_dim))
                layers_.append(nn.LayerNorm(hidden_dim))
                layers_.append(nn.GELU())
                if dropout > 0:
                    layers_.append(nn.Dropout(dropout))
                d = hidden_dim
            layers_.append(nn.Linear(d, out_dim))
            return nn.Sequential(*layers_)

        self.place_encoder = nn.Sequential(
            nn.Linear(self.place_in_dim, self.emb_dim),
            nn.LayerNorm(self.emb_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(self.emb_dim, self.emb_dim),
            nn.LayerNorm(self.emb_dim),
            nn.GELU(),
        )

        # 初始化 trans embedding（用一次粗聚合）
        self.trans_init = mlp(self.emb_dim * 3, self.emb_dim, hidden, n_layers=2)

        self.layers = int(max(0, layers))
        self.trans_updates = nn.ModuleList(
            [
                _DenseBipartiteGATUpdate(
                    emb_dim=self.emb_dim,
                    num_heads=heads,
                    head_dim=head_dim,
                    ff_hidden=ff_hidden,
                    dropout=gat_dropout,
                    edge_beta_init=beta_init,
                )
                for _ in range(self.layers)
            ]
        )
        self.place_updates = nn.ModuleList(
            [
                _DenseBipartiteGATUpdate(
                    emb_dim=self.emb_dim,
                    num_heads=heads,
                    head_dim=head_dim,
                    ff_hidden=ff_hidden,
                    dropout=gat_dropout,
                    edge_beta_init=beta_init,
                )
                for _ in range(self.layers)
            ]
        )

        # Actor head（完全不动）
        self.actor_head = mlp(self.emb_dim * 2, 1, hidden, n_layers=3)

        # Critic value head（原始接口保留：输入 [B,E]，输出 [B]）
        self.value_head = mlp(self.emb_dim, 1, hidden, n_layers=2)

        # 初始化原始模块权重（在 LLM 模块添加之前调用）
        self._init_weights()

        # ----------------------------------------------------------------
        # LLM Critic 增强模块（仅当 USE_LLM_CRITIC=True 时创建）
        # ----------------------------------------------------------------
        self.use_llm_critic = bool(getattr(Config, "USE_LLM_CRITIC", False))
        if self.use_llm_critic:
            nq = int(getattr(Config, "LLM_CRITIC_NQ", 8))
            llm_beta_init = float(getattr(Config, "LLM_CRITIC_BETA_INIT", 0.1))
            llm_path = str(getattr(Config, "LLM_MODEL_PATH", ""))

            # 模块 3：带 LoRA 微调的 Llama2-7b
            self.llm = LoraLlamaAdapter(llm_path)
            h_llm = self.llm.hidden_size

            # 模块 2：PN 状态 -> LLM inputs_embeds
            self.pre_proj = CriticStateToLlamaProjector(
                emb_dim=self.emb_dim,
                h_llm=h_llm,
                nq=nq,
                num_heads=4,
            )

            # 模块 4：LLM hidden states -> delta_global [B,E]
            self.post_proj = LlamaToCriticProjector(
                h_llm=h_llm,
                emb_dim=self.emb_dim,
            )

            # 模块 5：残差门控标量（初始值小，稳定训练早期）
            self.critic_scale = nn.Parameter(torch.tensor(llm_beta_init))

            # 模块 5：critic 残差 LayerNorm
            self.critic_ln = nn.LayerNorm(self.emb_dim)

            # 初始化 projector 的线性层（不碰 LLM 权重）
            self._init_projector_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _init_projector_weights(self):
        """初始化 pre_proj 和 post_proj 中的线性层（LLM 权重不受影响）。"""
        for mod_name in ["pre_proj", "post_proj"]:
            mod = getattr(self, mod_name, None)
            if mod is not None:
                for layer in mod.modules():
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight)
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)

    def _encode_pn_state(
        self,
        dyn_state: torch.Tensor,
        ctx: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        提取 PN 状态的图结构表示（供 forward 内 Actor 和 Critic 共享）。

        返回:
            place_emb  [B,P,E]   (GAT 更新后)
            trans_emb  [B,T,E]   (GAT 更新后)
            global_emb [B,E]     (GAT 更新后的 masked mean)
            place_mask [B,P]
            t_exists   [B,T]
        """
        B = dyn_state.shape[0]
        P, T, K = self.P, self.T, self.K

        # --- 解析 dynamic state ---
        m = dyn_state[:, 0:P]
        r_flat = dyn_state[:, P : P + P * K]
        r = r_flat.view(B, P, K)
        place_mask = dyn_state[:, P + P * K : P + P * K + P]  # [B,P]

        # --- 解析 context ---
        start_m = ctx["start_m"]
        goal_m = ctx["goal_m"]
        op_times = ctx["op_times"]
        lminus = ctx["lminus"]    # [B,P,T]
        lplus = ctx["lplus"]      # [B,P,T]
        t_exists = ctx["t_exists"]  # [B,T]

        # --- Place 语义特征 ---
        is_res = ((start_m > 0) & (goal_m > 0) & (start_m == goal_m)).to(m.dtype)
        is_start = ((start_m > 0) & (goal_m == 0)).to(m.dtype)
        is_end = ((start_m == 0) & (goal_m > 0)).to(m.dtype)
        is_op = (op_times > 0).to(m.dtype)
        type_oh = torch.stack([is_res, is_start, is_end, is_op], dim=-1)  # [B,P,4]

        place_feat = torch.cat(
            [m.unsqueeze(-1), r,
             start_m.unsqueeze(-1), goal_m.unsqueeze(-1),
             op_times.unsqueeze(-1), type_oh],
            dim=-1,
        )
        place_feat = place_feat * place_mask.unsqueeze(-1)
        place_emb = self.place_encoder(place_feat)  # [B,P,E]

        # --- 初始 trans embedding（用 global_emb_init + coarse aggregation）---
        global_emb_init = _masked_mean(place_emb, place_mask, dim=1)  # [B,E]
        global_expand_init = global_emb_init.unsqueeze(1).expand(-1, T, -1)  # [B,T,E]

        lminus_t = lminus.transpose(1, 2)  # [B,T,P]
        lplus_t = lplus.transpose(1, 2)    # [B,T,P]
        pre_count = lminus_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
        post_count = lplus_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pre_mean = torch.bmm(lminus_t, place_emb) / pre_count    # [B,T,E]
        post_mean = torch.bmm(lplus_t, place_emb) / post_count   # [B,T,E]
        trans_emb = self.trans_init(
            torch.cat([pre_mean, post_mean, global_expand_init], dim=-1)
        )  # [B,T,E]
        trans_emb = trans_emb * t_exists.unsqueeze(-1)

        # --- 构造 GAT 掩码 ---
        place_exists = (place_mask > 0.0)
        trans_exists = (t_exists > 0.0)

        # trans update: query=T, key=P => [B,T,P]
        mask_pre_tp = (lminus_t > 0) & place_exists.unsqueeze(1) & trans_exists.unsqueeze(-1)
        mask_post_tp = (lplus_t > 0) & place_exists.unsqueeze(1) & trans_exists.unsqueeze(-1)
        w_pre_tp = lminus_t
        w_post_tp = lplus_t

        # place update: query=P, key=T => [B,P,T]
        mask_pre_pt = (lminus > 0) & place_exists.unsqueeze(-1) & trans_exists.unsqueeze(1)
        mask_post_pt = (lplus > 0) & place_exists.unsqueeze(-1) & trans_exists.unsqueeze(1)
        w_pre_pt = lminus
        w_post_pt = lplus

        # --- 多跳 bipartite GAT 更新 ---
        for i in range(self.layers):
            trans_emb = self.trans_updates[i](
                query_emb=trans_emb,
                key_emb=place_emb,
                mask_pre=mask_pre_tp,
                w_pre=w_pre_tp,
                mask_post=mask_post_tp,
                w_post=w_post_tp,
                query_exists=t_exists,
            )
            place_emb = self.place_updates[i](
                query_emb=place_emb,
                key_emb=trans_emb,
                mask_pre=mask_pre_pt,
                w_pre=w_pre_pt,
                mask_post=mask_post_pt,
                w_post=w_post_pt,
                query_exists=place_mask,
            )
            trans_emb = trans_emb * t_exists.unsqueeze(-1)
            place_emb = place_emb * place_mask.unsqueeze(-1)

        # GAT 更新后的全局嵌入
        global_emb = _masked_mean(place_emb, place_mask, dim=1)  # [B,E]

        return place_emb, trans_emb, global_emb, place_mask, t_exists

    def forward(
        self,
        dyn_state: torch.Tensor,
        ctx: Dict[str, torch.Tensor],
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if dyn_state.dim() == 1:
            dyn_state = dyn_state.unsqueeze(0)

        T = self.T

        # 共享的 PN 状态编码（place_emb, trans_emb, global_emb, place_mask, t_exists）
        place_emb, trans_emb, global_emb, place_mask, t_exists = \
            self._encode_pn_state(dyn_state, ctx)

        global_expand = global_emb.unsqueeze(1).expand(-1, T, -1)  # [B,T,E]

        # ===== Actor：per-transition logits（完全不变）=====
        actor_in = torch.cat([trans_emb, global_expand], dim=-1)  # [B,T,2E]
        logits = self.actor_head(actor_in).squeeze(-1)             # [B,T]
        logits = logits.masked_fill(t_exists <= 0, -1e9)
        if action_mask is not None:
            logits = logits.masked_fill(action_mask <= 0, -1e9)

        # ===== Critic：原始路径 或 LLM 增强路径 =====
        if self.use_llm_critic:
            # 1. pre_proj：PN 状态 -> LLM inputs_embeds
            inputs_embeds, (s, e) = self.pre_proj(place_emb, global_emb, place_mask)

            # 2. LoraLlama：inputs_embeds -> last_hidden_state（LoRA 参数参与梯度更新）
            attention_mask = torch.ones(
                inputs_embeds.shape[:2],
                dtype=torch.long,
                device=inputs_embeds.device,
            )
            last_hidden_state = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
            )  # [B,Nq+1,H_llm]

            # 3. post_proj：取状态 token 部分 -> delta_global [B,E]
            state_hidden = last_hidden_state[:, s:e, :]
            delta_global = self.post_proj(state_hidden)            # [B,E]

            # 4. 残差增强 + 原始 value_head
            enhanced_global = self.critic_ln(
                global_emb + self.critic_scale * delta_global
            )
            values = self.value_head(enhanced_global).squeeze(-1)  # [B]
        else:
            # 原始 Critic 路径（USE_LLM_CRITIC=False 时退回）
            values = self.value_head(global_emb).squeeze(-1)        # [B]

        return logits, values


def build_actor_critic_network() -> nn.Module:
    """根据 Config.AC_NET_TYPE 选择网络实现。"""
    net_type = str(getattr(Config, "AC_NET_TYPE", "mlp")).lower()
    if net_type in ("gat", "attention"):
        return TransitionConditionedActorCriticGATNetwork()
    return TransitionConditionedActorCriticNetwork()
