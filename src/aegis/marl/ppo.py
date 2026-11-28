"""PPO for the two agents, three ways (docs/PROJECT_STATUS.md §3.8):

  ppo    one coordinator: both actors also see the global state, and one central critic (centralised execution)
  ippo   independent learners: local actors, and a critic per stock-agent on its local observation
  mappo  local actors with a central critic on the global state (centralised training, decentralised execution)

Actors are shared across stocks. One step is one decision: evidence actions, then allocator actions, then the
team reward. Starting settings from the plan: 8 parallel replays, 64 steps per rollout, gamma 0.99, GAE 0.95,
clip 0.2, learning rate 3e-4, 4 epochs, MLP [128, 128].
"""

import hashlib
import io
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from aegis.marl.env import A_FEATURES, E_FEATURES, G_FEATURES, Env
from aegis.marl.policies import HOLD, UP, alloc_mask, to_target

KINDS = ("ppo", "ippo", "mappo")
NE, NA, NG = len(E_FEATURES), len(A_FEATURES), len(G_FEATURES)


@dataclass(frozen=True)
class Config:
    envs: int = 8
    steps: int = 64
    episode: int = 26          # decisions per training episode, about half a year
    updates: int = 150
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 128
    hidden: tuple = (128, 128)
    entropy: float = 0.01
    value_coef: float = 0.5
    reward_scale: float = 100.0  # rewards are NAV fractions; percent units keep the critic well scaled


def mlp(i, o, hidden):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class Agents(nn.Module):
    def __init__(self, kind, cfg=Config()):
        super().__init__()
        assert kind in KINDS
        self.kind = kind
        extra = kind == "ppo"
        self.e = mlp(NE + (NG + NE if extra else 0), 2, cfg.hidden)
        self.a = mlp(NA + (NG + NA if extra else 0), 4, cfg.hidden)
        self.v = mlp(NE, 1, cfg.hidden) if kind == "ippo" else mlp(NG + 2 * NE, 1, cfg.hidden)

    @staticmethod
    def _ctx(x, g):  # (B, N, F), (B, G) -> local features plus the global state and the stock average
        return torch.cat([x, g[:, None, :].expand(-1, x.shape[1], -1), x.mean(1, keepdim=True).expand_as(x)], -1)

    def e_logits(self, e, g):
        return self.e(self._ctx(e, g) if self.kind == "ppo" else e)

    def a_logits(self, a, g):
        return self.a(self._ctx(a, g) if self.kind == "ppo" else a)

    def value(self, e, g):  # (B, N) for ippo, (B, 1) otherwise
        if self.kind == "ippo":
            return self.v(e).squeeze(-1)
        return self.v(torch.cat([g, e.mean(1), e.amax(1)], -1))


def masked(logits, mask):
    return torch.distributions.Categorical(logits=logits.masked_fill(~mask, -1e9))


def evidence_mask(env):
    m = np.ones((env.n, 2), bool)
    m[:, 1] = env.gate()
    return m


def digest(net):
    buf = io.BytesIO()
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()[:16]


class Learned:
    """A trained network as a policy: greedy, masked, deterministic."""

    def __init__(self, net, name=None):
        self.net, self.name = net.eval(), name or net.kind

    def evidence(self, env, obs):
        with torch.no_grad():
            le = self.net.e_logits(torch.as_tensor(obs)[None], torch.as_tensor(env.global_state())[None])[0]
        le = le.masked_fill(~torch.as_tensor(evidence_mask(env)), -1e9)
        return (le.argmax(-1) == 1).numpy(), (le[:, 1] - le[:, 0]).numpy()

    def allocate(self, env, obs):
        with torch.no_grad():
            la = self.net.a_logits(torch.as_tensor(obs)[None], torch.as_tensor(env.global_state())[None])[0]
        la = la.masked_fill(~torch.as_tensor(alloc_mask(env)), -1e9)
        return to_target(env, la.argmax(-1).numpy(), (la[:, UP] - la[:, HOLD]).numpy())


def train(market, kind, seed, window, cfg=Config(), log=None):
    """Train on the decisions in window = (start, length). Returns the network and per-update mean reward."""
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    net = Agents(kind, cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    envs = [Env(market, record=False) for _ in range(cfg.envs)]
    start, length = window

    def new_episode(env):
        env.reset(int(rng.integers(start, start + length - cfg.episode + 1)), cfg.episode)

    for env in envs:
        new_episode(env)
    history = []
    for update in range(cfg.updates):
        B = {k: [] for k in ("e", "g", "em", "ea", "elp", "a", "am", "aa", "alp", "v", "r", "d")}
        for _ in range(cfg.steps):
            e = np.stack([env.evidence_obs() for env in envs])
            g = np.stack([env.global_state() for env in envs])
            em = np.stack([evidence_mask(env) for env in envs])
            with torch.no_grad():
                te, tg = torch.as_tensor(e), torch.as_tensor(g)
                le = net.e_logits(te, tg)
                de = masked(le, torch.as_tensor(em))
                ea = de.sample()
                v = net.value(te, tg)
            pri = (le[..., 1] - le[..., 0]).numpy()
            for j, env in enumerate(envs):
                env.check(ea[j].numpy() == 1, pri[j])
            a = np.stack([env.alloc_obs() for env in envs])
            am = np.stack([alloc_mask(env) for env in envs])
            with torch.no_grad():
                la = net.a_logits(torch.as_tensor(a), tg)
                da = masked(la, torch.as_tensor(am))
                aa = da.sample()
            score = (la[..., UP] - la[..., HOLD]).numpy()
            r, d = [], []
            for j, env in enumerate(envs):
                r.append(env.trade(to_target(env, aa[j].numpy(), score[j])) * cfg.reward_scale)
                d.append(env.done)
                if env.done:
                    new_episode(env)
            for k, x in (("e", e), ("g", g), ("em", em), ("ea", ea.numpy()), ("elp", de.log_prob(ea).numpy()),
                         ("a", a), ("am", am), ("aa", aa.numpy()), ("alp", da.log_prob(aa).numpy()),
                         ("v", v.numpy()), ("r", np.array(r)), ("d", np.array(d))):
                B[k].append(x)
        with torch.no_grad():
            last = net.value(torch.as_tensor(np.stack([env.evidence_obs() for env in envs])),
                             torch.as_tensor(np.stack([env.global_state() for env in envs]))).numpy()
        S = {k: np.stack(x) for k, x in B.items()}  # (T, envs, ...)
        v = S["v"]
        r = S["r"].reshape(r_shape := (cfg.steps, cfg.envs) + (1,) * (v.ndim - 2))
        notdone = 1.0 - S["d"].reshape(r_shape)
        adv = np.zeros_like(v)
        gae = np.zeros_like(last)
        for t in reversed(range(cfg.steps)):
            nxt = last if t == cfg.steps - 1 else v[t + 1]
            delta = r[t] + cfg.gamma * nxt * notdone[t] - v[t]
            gae = delta + cfg.gamma * cfg.lam * notdone[t] * gae
            adv[t] = gae
        ret = adv + v
        flat = lambda x: torch.as_tensor(x.reshape(cfg.steps * cfg.envs, *x.shape[2:]))  # noqa: E731
        T = {k: flat(S[k]) for k in ("e", "g", "em", "ea", "elp", "a", "am", "aa", "alp")}
        T["adv"], T["ret"] = flat(adv), flat(ret)
        n = cfg.steps * cfg.envs
        for _ in range(cfg.epochs):
            for idx in torch.as_tensor(rng.permutation(n)).split(cfg.minibatch):
                b = {k: x[idx] for k, x in T.items()}
                A = b["adv"]
                A = (A - A.mean()) / (A.std() + 1e-8)
                A = A if A.ndim == 2 and A.shape[1] > 1 else A.reshape(-1, 1)  # per stock (ippo) or team
                loss = 0.0
                for logits, mask, act, old in ((net.e_logits(b["e"], b["g"]), b["em"], b["ea"], b["elp"]),
                                               (net.a_logits(b["a"], b["g"]), b["am"], b["aa"], b["alp"])):
                    dist = masked(logits, mask)
                    ratio = torch.exp(dist.log_prob(act) - old)
                    choice = (mask.sum(-1) > 1).float()  # agents with a single valid action carry no gradient
                    obj = torch.min(ratio * A, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * A)
                    w = choice / choice.sum().clamp(min=1)
                    loss = loss - (obj * w).sum() - cfg.entropy * (dist.entropy() * w).sum()
                vpred = net.value(b["e"], b["g"])
                loss = loss + cfg.value_coef * ((vpred - b["ret"].reshape(vpred.shape)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        history.append(float(S["r"].mean()))
        if log and update % 25 == 0:
            log(f"{kind} seed {seed} update {update}: mean reward {history[-1]:.4f}")
    return net, history
