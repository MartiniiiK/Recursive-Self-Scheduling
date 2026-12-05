"""Quick probe: run the trained greedy policy on a few PN instances and report makespan.

This is only a sanity check of the extracted codebase; it does not modify anything.
"""
import importlib
import os
import sys

SRC = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora"
PNF = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"
MODELS = os.path.join(SRC, "summary/Training_result_03/Models")
sys.path.insert(0, SRC)

import numpy as np
import torch

Config = importlib.import_module("Config").Config
Config.PN_FILES_DIR = PNF
# The shipped checkpoints in Training_result_03 were trained WITHOUT the LLM critic.
# Disabling it keeps the architecture identical to the checkpoint's parameter set.
Config.USE_LLM_CRITIC = False
PPOAgent = importlib.import_module("Agent").PPOAgent
PN_Environment = importlib.import_module("Environment").PN_Environment
PN = importlib.import_module("PN").PN


def make_agent(pn_name):
    ckpt = os.path.join(MODELS, f"model_best_{pn_name}.pth")
    agent = PPOAgent()
    state = torch.load(ckpt, map_location=Config.DEVICE)
    agent.net.load_state_dict(state, strict=False)
    agent.net.eval()
    return agent


@torch.no_grad()
def greedy_rollout(agent, pn_name):
    env = PN_Environment(pn_name=pn_name)
    state, am = env.reset()
    done = False
    steps = 0
    info = {}
    while not done:
        dyn, ctx = state
        s = torch.tensor(dyn, dtype=torch.float32, device=Config.DEVICE).unsqueeze(0)
        ctx_b = agent._stack_context([ctx])
        a = torch.tensor(am, dtype=torch.float32, device=Config.DEVICE).unsqueeze(0)
        logits, values = agent.net(s, ctx_b, a)
        logits = logits.squeeze(0)
        valid = np.where(np.asarray(am) > 0)[0]
        action = int(valid[np.argmax(logits[valid].cpu().numpy())])
        state, am, r, done, info = env.step(action)
        steps += 1
    return info, steps


if __name__ == "__main__":
    pns = sys.argv[1:] or ["ChenFig5_11", "new4x3_2222", "ChenFig6_111", "Chen2011Big_33333"]
    for name in pns:
        agent = make_agent(name)
        info, steps = greedy_rollout(agent, name)
        pn = PN(name)
        print(
            f"{name:22s} P={pn.N_P:3d} T={pn.N_T:3d} steps={steps:4d} "
            f"status={'OK' if info.get('success') else ('DEADLOCK' if info.get('deadlock') else 'TIMEOUT')} "
            f"makespan={info.get('makespan')}"
        )
