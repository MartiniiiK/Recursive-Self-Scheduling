"""Compact examples of prompts that actually reached the evolve policy.

Selection runs after the round has been logged. It never calls the model,
rebuilds a schedule, or infers a missing prompt from a later model response.
"""

from __future__ import annotations

import json
from pathlib import Path


_STAGES = {
    "bootstrap": ("启动自蒸馏", "从实例与变迁标签生成候选。已验证的训练样本复用该输入。"),
    "evidence": ("首个经验入口", "根据已知结果和可阅读的经验入口选择研究材料。"),
    "second_evidence": ("第二个经验入口", "根据第一项选择决定是否再读一项经验。"),
    "archive_round": ("历史轮次", "从已经归档的轮次中选择一轮。"),
    "contrast": ("历史对照", "从已测量的历史对照中选择阅读对象。"),
    "case": ("历史轨迹", "从已选轮次中选择一条轨迹。"),
    "cut": ("候选衔接点", "根据已选轨迹和当时的资源状态提名衔接点。"),
    "start": ("实际起点", "从初态与可选衔接点中选择本组起点。"),
    "revision": ("底稿修订", "选择自由续排或保留底稿，并确定是否继续修订。"),
    "later_edit": ("后续修订", "根据已选位置决定是否追加修订。"),
    "policy": ("资源对照选择", "决定是否使用已测量的资源协调对照。"),
    "archive_choice": ("历史导航", "旧账本只记录了导航选择，未标注细分阶段。"),
    "plan_free": ("回放规划", "基础模型依据当前现场与所选经验提出计划。"),
    "plan_menu": ("约束规划", "从已有的可检验条件中选择计划或放弃。"),
    "wave_observation": ("选中并实际展示的资源经验", "在当前时钟下对照所选第一波排程的实测窗口，是否沿用由模型决定。"),
    "fresh_first": ("Fresh 首段", "从初态输出直接执行的变迁。"),
    "fresh_next": ("Fresh 续段", "根据已执行动作、车间实况与可用经验继续排程。"),
    "replay_first": ("Replay 首段", "从继承的标识、剩余时钟与已选材料开始修订。"),
    "replay_next": ("Replay 续段", "根据本次执行后的实况继续修订或续排。"),
}


def remember_plan(runner, r, wave, slot, messages, *, ids=None):
    """Add the planning input to the same prompt table as menus and segments."""
    kind = "plan_menu" if ids is not None else "plan_free"
    if ids is None:
        # StepLoRAPolicy.generate uses tokenizer defaults (including special
        # tokens), unlike encode_intent_prompt. Ignore only batch padding.
        policy = runner.policy
        if getattr(policy, "tok", None) is not None:
            ids = policy.tok([policy.render(messages)], truncation=True,
                             max_length=policy.cfg.max_prompt_tokens,
                             return_token_type_ids=False)["input_ids"][0]
    if ids is not None and not len(ids):
        raise ValueError(f"empty {kind} prompt for round {r}, wave {wave}, slot {slot}")
    return runner.store.put_prompt(kind, json.dumps(messages, ensure_ascii=False),
                                   len(ids) if ids is not None else 0, ids)


def _latest(con, draws):
    # Draws are ordered by round, then slot. Keep a pointer, not thousands of
    # token sequences. Intermittent stages retain the last time they appeared.
    latest = {}
    boot = con.execute("select sha from prompt where kind='bootstrap' order by rowid desc limit 1").fetchone()
    if boot:
        latest["bootstrap", 0] = (boot[0], 0, "bootstrap", "")
    for draw in draws:
        system = (draw.get("anchor") or {}).get("system") or {}
        if not system:
            continue
        wave = int(system.get("wave") or 0)

        def add(stage, sha, info=""):
            if sha:
                latest[stage, wave] = (sha, draw["round"], draw["draw_id"], info)

        for choice in system.get("archive_choices", []):
            stage = choice.get("stage") or choice.get("kind") or "archive_choice"
            index = choice.get("choice")
            info = f"选择序号 {index}（从 0 开始）"
            if choice.get("kind") == "wave_stratified":
                info += (f" · 第 {choice['stratum'] + 1}/{choice['strata']} 层"
                         f" · 边际概率 {choice['probabilities'][index]:.5g}")
            add(stage, choice.get("prompt_sha"), info)
        add("plan_menu" if system.get("plan_example") else "plan_free", system.get("plan_prompt_sha"))
        origin = "fresh" if system.get("root") else "replay"
        segments = list(system.get("segments") or [])
        failed = system.get("failed_segment")
        if failed and (not segments or failed["start"] != segments[-1]["start"]):
            segments.append(failed)
        for i, seg in enumerate(segments):
            info = f"段前已执行 {seg['start']} 步"
            observation = seg.get("wave_observation")
            if observation and observation["display"] in ("full", "compact", "summary"):
                info += f" · 参考 {observation['draw_id']} · {observation['display']}"
                add("wave_observation", seg.get("prompt_sha"), info)
            add(origin + ("_first" if i == 0 else "_next"), seg.get("prompt_sha"), info)
    # Avoid reprinting the same long input if the last ordinary segment
    # already demonstrates the wave-one reference.
    special = ("wave_observation", 2)
    if special in latest and any(v[0] == latest[special][0] for k,v in latest.items() if k != special):
        del latest[special]
    return latest


def write_prompt_samples(con, draws, out, tokenizer=None):
    """Write one latest example per stage and wave. The DB stays read-only."""
    samples = _latest(con, draws)
    if not samples:
        return False
    lines = ["# RSS 实际提示词样例", "",
             "每个阶段在每一波只保留最后一次出现的样例。组内共享的输入标注其中一条提案。"
             "未发生的模型调用没有样例。训练和更新后的测量复用生成时的动作输入。", "",
             "启动输入由 `sampling.py::_reconstruct_pool` 生成，经验与起点菜单由 "
             "`agent_archive.py::choose_agendas` 组织。回放规划和动作段使用 "
             "`system_rollout.py::_messages`，其中规划、首段和续段的现场信息随阶段变化。", "",
             "每个 SHA 对应 `record.sqlite` 中 `prompt.sha`。原始消息和输入编号分别保存在 "
             "`prompt.text` 与 `prompt.ids_json`。", ""]
    if tokenizer is None:
        lines.extend(["当前导出使用账本中的原始消息，未解码聊天模板和截断后的输入。", ""])
    if any(k[0].startswith("replay_") for k in samples) and not any(k[0].startswith("plan_") for k in samples):
        lines.extend(["该账本未保存回放规划输入，无法据此还原规划提示。", ""])
    order = {key: i for i, key in enumerate(_STAGES)}
    for stage, wave in sorted(samples, key=lambda key: (order.get(key[0], len(order)), key[1])):
        sha, rnd, draw_id, info = samples[stage, wave]
        row = con.execute("select text, n_tokens, ids_json from prompt where sha=?", (sha,)).fetchone()
        if row is None:
            raise ValueError(f"missing {stage} prompt {sha} for {draw_id}")
        raw, count, encoded = row
        title, description = _STAGES.get(stage, (stage, ""))
        lines += [f"## {title}" + (f" · 第 {wave} 波" if wave else ""), "", description, "",
                  f"第 {rnd} 轮 · `{draw_id}`" + (f" · {info}" if info else ""), "",
                  f"SHA `{sha}`", ""]
        if tokenizer is not None and encoded:
            ids = json.loads(encoded)
            if len(ids) != count:
                raise ValueError(f"wrong prompt length for {sha}")
            body = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            lines.append(f"模型输入共 {count} 个 token，以下保留特殊标记并去除批次补齐。")
        else:
            body = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in json.loads(raw))
            lines.append("以下为原始消息。")
        fence = "```"
        while fence in body:
            fence += "`"
        lines.extend(["", fence + "text", body, fence, ""])
    target = Path(out) / "prompt_samples.md"
    temp = target.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(target)
    return True
