"""Trainable rule-selection policies for the dynamic, makespan-oriented benchmark."""
import copy
from collections import deque
import random

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical
import torch.nn.functional as F

from dispatch import apply, choices, load_env, makespan, priority, state

N = 12
GAMMA = 0.98


def mlp(outputs, inputs=5):
    return nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outputs))


def tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def optimize(optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    for group in optimizer.param_groups:
        nn.utils.clip_grad_norm_(group["params"], 5.0)
    optimizer.step()


class Dueling(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = mlp(64)
        self.adv = nn.Linear(64, N)
        self.value = nn.Linear(64, 1)

    def forward(self, x):
        hidden = self.base(x)
        advantages = self.adv(hidden)
        return self.value(hidden) + advantages - advantages.mean(-1, keepdim=True)


class IDDQN(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = Dueling()
        self.target = copy.deepcopy(self.q)
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=3e-4)
        self.memory = deque(maxlen=8192)
        self.priorities = deque(maxlen=8192)
        self.updates = 0

    def rule(self, s, train):
        if train and random.random() < max(.05, .8 * .997 ** self.updates):
            return random.randrange(N)
        return int(self.q(tensor(s)).argmax())

    def learn(self, s, action, reward, ns, done):
        self.memory.append((s, action, reward, ns, done))
        self.priorities.append(max(self.priorities, default=1))
        weights = np.asarray(self.priorities) ** .6
        weights /= weights.sum()
        idx = np.random.choice(len(weights), min(32, len(weights)), p=weights)
        s, a, r, ns, d = zip(*(self.memory[i] for i in idx))
        pred = self.q(tensor(s)).gather(1, torch.tensor(a)[:, None]).flatten()
        with torch.no_grad():
            greedy = self.q(tensor(ns)).argmax(1, keepdim=True)
            target = tensor(r) + GAMMA * (1-tensor(d)) * self.target(tensor(ns)).gather(1, greedy).flatten()
        errors = (target-pred).detach().abs().tolist()
        importance = (len(weights) * weights[idx]) ** -.4
        optimize(self.optimizer, (tensor(importance / importance.max()) *
                                  F.smooth_l1_loss(pred, target, reduction="none")).mean())
        for i, error in zip(idx, errors):
            self.priorities[i] = error + .001
        self.updates += 1
        if self.updates % 32 == 0:
            self.target.load_state_dict(self.q.state_dict())


class PPOOptions(nn.Module):
    """PPO on the joint option-termination, option-selection and dispatch action."""
    def __init__(self):
        super().__init__()
        self.options = mlp(3)
        self.termination = mlp(3)
        self.intra = mlp(3 * N)
        self.value = mlp(1)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=3e-4)

    def decision(self, s, prev, train, recorded=None):
        x = tensor(s)
        options = Categorical(logits=self.options(x))
        gate = Bernoulli(logits=self.termination(x)[max(prev, 0)])
        if recorded is None:
            renew = prev < 0 or (bool(gate.sample()) if train else bool(gate.probs >= .5))
            chosen = (int(options.sample()) if train else int(options.probs.argmax())) if renew else prev
            inner = Categorical(logits=self.intra(x).reshape(3, N)[chosen])
            action = int(inner.sample()) if train else int(inner.probs.argmax())
        else:
            renew, chosen, action = recorded
            inner = Categorical(logits=self.intra(x).reshape(3, N)[chosen])
        logp = inner.log_prob(torch.tensor(action))
        if prev >= 0:
            logp = logp + gate.log_prob(tensor(float(renew)))
        if renew:
            logp = logp + options.log_prob(torch.tensor(chosen))
        return (renew, chosen, action), logp

    def learn_episode(self, trajectory):
        total, returns = 0.0, []
        for _, _, _, _, r in reversed(trajectory):
            total = r + GAMMA * total
            returns.append(total)
        targets = tensor(returns[::-1])
        states = tensor([row[0] for row in trajectory])
        old = tensor([row[3] for row in trajectory])
        advantage = targets - self.value(states).flatten().detach()
        for _ in range(4):
            logs = torch.stack([self.decision(s, p, True, a)[1] for s, p, a, _, _ in trajectory])
            ratio = (logs - old).exp()
            objective = torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage)
            optimize(self.optimizer, -objective.mean() + .5 * F.mse_loss(self.value(states).flatten(), targets))


class DiscreteSAC(nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.actor = mlp(actions)
        self.q = nn.ModuleList([mlp(actions), mlp(actions)])
        self.target = copy.deepcopy(self.q)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=3e-4)
        self.memory = deque(maxlen=8192)

    def select(self, s, train):
        policy = Categorical(logits=self.actor(tensor(s)))
        return int(policy.sample() if train else policy.probs.argmax())

    def learn(self, transition):
        self.memory.append(transition)
        s, a, r, ns, d = zip(*random.sample(self.memory, min(32, len(self.memory))))
        alpha = .1
        with torch.no_grad():
            logs = self.actor(tensor(ns)).log_softmax(-1)
            qs = torch.minimum(*(q(tensor(ns)) for q in self.target))
            target = tensor(r) + GAMMA * (1-tensor(d)) * (logs.exp()*(qs-alpha*logs)).sum(-1)
        pred = [q(tensor(s)).gather(1, torch.tensor(a)[:, None]).flatten() for q in self.q]
        optimize(self.q_opt, sum(F.mse_loss(v, target) for v in pred))
        logs = self.actor(tensor(s)).log_softmax(-1)
        qs = torch.minimum(*(q(tensor(s)).detach() for q in self.q))
        optimize(self.actor_opt, (logs.exp() * (alpha * logs - qs)).sum(-1).mean())
        with torch.no_grad():
            for target_p, p in zip(self.target.parameters(), self.q.parameters()):
                target_p.lerp_(p, .02)


class ObjectiveWorker(nn.Module):
    """Lower-level A2C: choose the sequencing rule, then a routing rule conditioned on it."""
    def __init__(self):
        super().__init__()
        self.task = mlp(6)
        self.machine = mlp(2, inputs=6)
        self.value = mlp(1)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=3e-4)

    def decisions(self, s, train, recorded=None):
        x = tensor(s)
        tasks = Categorical(logits=self.task(x))
        task = recorded // 2 if recorded is not None else int(tasks.sample() if train else tasks.probs.argmax())
        routes = Categorical(logits=self.machine(torch.cat([x, tensor([task / 5])])))
        route = recorded % 2 if recorded is not None else int(routes.sample() if train else routes.probs.argmax())
        logp = tasks.log_prob(torch.tensor(task)) + routes.log_prob(torch.tensor(route))
        return 2 * task + route, logp

    def learn_episode(self, history):
        total, returns = 0.0, []
        for _, _, reward in reversed(history):
            total = reward + GAMMA * total
            returns.append(total)
        targets = tensor(returns[::-1])
        baseline = self.value(tensor([s for s, _, _ in history])).flatten()
        logps = torch.stack([self.decisions(s, True, rule)[1] for s, rule, _ in history])
        advantage = targets - baseline
        optimize(self.optimizer, -(logps * advantage.detach()).mean() + .5 * advantage.square().mean())


class HMPSAC(nn.Module):
    def __init__(self):
        super().__init__()
        self.control = DiscreteSAC(3)
        self.workers = nn.ModuleList([ObjectiveWorker() for _ in range(3)])


def episode(model, path, train=False, expert=None):
    env = load_env(path)
    return dispatch_episode(model, lambda: env._sim.is_finished(), lambda: choices(env),
                            lambda actions: state(env, actions), lambda rule, actions: priority(rule, actions),
                            lambda action: apply(env, action), lambda: makespan(env), train, expert)


def dispatch_episode(model, finished, legal, observe, select, step, clock, train=False, expert=None):
    history, previous, steps = [], -1, 0
    while not finished():
        actions = legal()
        s = observe(actions)
        with torch.no_grad():
            if isinstance(model, PPOOptions):
                decision, logp = model.decision(s, previous, train)
                _, option, rule = decision
            elif isinstance(model, HMPSAC):
                option = expert if expert is not None else model.control.select(s, train)
                rule, _ = model.workers[option].decisions(s, train and expert is not None)
            else:
                rule = model.rule(s, train)
        reward = step(select(rule, actions))
        done = finished()
        ns = observe([] if done else legal())
        if train:
            if isinstance(model, IDDQN):
                model.learn(s, rule, reward[0], ns, done)
            elif isinstance(model, PPOOptions):
                history.append((s, previous, decision, float(logp), float(reward[0])))
            elif expert is None:
                model.control.learn((s, option, reward[0], ns, done))
            else:
                history.append((s, rule, float(reward[expert])))
        if isinstance(model, PPOOptions):
            previous = option
        steps += 1
    if train and history:
        learner = model.workers[expert] if isinstance(model, HMPSAC) else model
        learner.learn_episode(history)
    return {"makespan": clock(), "decisions": steps}


MODELS = {"iddqn": IDDQN, "ppo-oc": PPOOptions, "hmpsac": HMPSAC}
