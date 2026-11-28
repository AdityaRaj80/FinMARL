"""The rungs of the comparison ladder that aren't trained by PPO: fixed pipeline, heuristic bands, bandit.

Every policy answers the same two calls, under the same gate, budget, limits and costs:
  evidence(env, obs) -> (request, priority)     allocate(env, obs) -> target weights
"""

import numpy as np

from aegis.marl.env import E_FEATURES, EPS, STEP
from aegis.paper import LIMITS

HOLD, UP, DOWN, FLAT = range(4)
TOP_K = 8


def to_target(env, actions, scores):
    """Allocator actions -> a target inside every limit. Ups go in score order while gross and sector allow."""
    held = env.w.copy()
    target = held.copy()
    target[actions == DOWN] = np.maximum(held[actions == DOWN] - STEP, 0.0)
    target[actions == FLAT] = 0.0
    target = np.minimum(target, LIMITS.max_name)  # drift can carry a name over its cap; never ask for that
    for i in np.argsort(-np.asarray(scores, float), kind="stable"):
        if actions[i] != UP:
            continue
        new = min(held[i] + STEP, LIMITS.max_name)
        same = env.sec == env.sec[i]
        if target.sum() - target[i] + new <= LIMITS.max_gross + EPS and \
                target[same].sum() - target[i] + new <= LIMITS.max_sector + EPS:
            target[i] = new
    return env.limit(target)


def alloc_mask(env):
    """(N, 4) valid actions: up needs fresh valid evidence and room under the cap; down and flat need a holding."""
    held = env.w > EPS
    m = np.ones((env.n, 4), bool)
    m[:, UP] = env.buyable() & (env.w < LIMITS.max_name - EPS)
    m[:, DOWN] = held
    m[:, FLAT] = held
    return m


def run_episode(env, policy, start=0, length=None):
    env.reset(start, length)
    while not env.done:
        req, pri = policy.evidence(env, env.evidence_obs())
        env.check(req, pri)
        env.trade(policy.allocate(env, env.alloc_obs()))
    return env


class Fixed:
    """The Step 5 replay rule: the TOP_K best positive lower bounds at 1/TOP_K, checked before every buy."""

    name = "fixed"

    def desired(self, env):
        lcb = np.where(np.isfinite(env.m.mu[env.k]), np.nan_to_num(env.m.lcb[env.k]), -np.inf)
        best = [i for i in np.argsort(-lcb, kind="stable")[:TOP_K] if lcb[i] > 0]
        w = np.zeros(env.n)
        w[best] = 1 / TOP_K
        return w, lcb

    def evidence(self, env, obs):
        w, lcb = self.desired(env)
        self._w = w
        return (w > env.w + 0.01) & ~env.fresh(), lcb

    def allocate(self, env, obs):
        return self._w


class Heuristic(Fixed):
    """Holding bands: enter in the top TOP_K with a positive bound, exit only past exit_rank or a negative bound."""

    def __init__(self, exit_rank=16, exit_lcb=-0.005):
        self.exit_rank, self.exit_lcb = exit_rank, exit_lcb
        self.name = f"heuristic_{exit_rank}"

    def desired(self, env):
        lcb = np.where(np.isfinite(env.m.mu[env.k]), np.nan_to_num(env.m.lcb[env.k]), -np.inf)
        order = list(np.argsort(-lcb, kind="stable"))
        pos = {i: r for r, i in enumerate(order)}
        keep = [i for i in order if env.w[i] > EPS and pos[i] < self.exit_rank and lcb[i] > self.exit_lcb]
        new = [i for i in order[:TOP_K] if lcb[i] > 0 and i not in keep]
        chosen = (keep + new)[:TOP_K]
        w = np.zeros(env.n)
        w[chosen] = 1 / TOP_K
        return w, lcb


class Bandit:
    """Contextual bandit over the allocator's actions, one ridge model per action on the local features.

    History gives every action's one-decision reward, so the bandit is fitted on full counterfactual feedback
    collected along a behaviour policy's path. It checks evidence for the names it would like to buy.
    """

    name = "bandit"

    def __init__(self, alpha=10.0):
        self.alpha = alpha
        self.coef = None

    def _x(self, obs):
        x = obs[:, : len(E_FEATURES)]
        return np.column_stack([np.ones(len(x)), x])

    def fit(self, env, start, length, behaviour=None, seed=0):
        rng = np.random.default_rng(seed)
        behaviour = behaviour or Fixed()
        xs, ys = [], []
        env.reset(start, length)
        while not env.done:
            req, pri = behaviour.evidence(env, env.evidence_obs())
            env.check(req, pri)
            obs = env.alloc_obs()
            xs.append(self._x(obs))
            ys.append(self.counterfactual(env))
            target = behaviour.allocate(env, obs)
            if rng.random() < 0.3:  # explore: perturb the behaviour's book so other states are visited
                a = np.where(alloc_mask(env), rng.random((env.n, 4)), -1).argmax(1)
                target = to_target(env, a, rng.random(env.n))
            env.trade(target)
        x, y = np.vstack(xs), np.vstack(ys)
        eye = self.alpha * np.eye(x.shape[1])
        eye[0, 0] = 0
        self.coef = np.linalg.solve(x.T @ x + eye, x.T @ y)  # (features + 1, 4)
        return self

    @staticmethod
    def counterfactual(env):
        """Each action's reward for each name over the coming holding period, at the current weights."""
        m, k = env.m, env.k
        s0 = m.dec[k]
        s1 = m.dec[k + 1] if k + 1 < len(m.dec) else len(m.sessions) - 1
        ret = m.opens[s1] / m.opens[min(s0 + 1, s1)] - 1
        cash = np.prod(1 + m.rf[s0 + 1:s1]) - 1
        held = env.w
        levels = np.column_stack([held, np.minimum(held + STEP, LIMITS.max_name), np.maximum(held - STEP, 0), 0 * held])
        fee = env.c.cost_bps / 1e4 * (1 + env.c.turnover)
        return levels * (ret - cash)[:, None] - fee * np.abs(levels - held[:, None])

    def scores(self, env, obs):
        return self._x(obs) @ self.coef

    def evidence(self, env, obs):
        q = self.scores(env, obs)
        q[:, UP] = np.where(env.w < LIMITS.max_name - EPS, q[:, UP], -np.inf)
        return (q.argmax(1) == UP) & ~env.fresh(), q[:, UP] - q[:, HOLD]

    def allocate(self, env, obs):
        q = np.where(alloc_mask(env), self.scores(env, obs), -np.inf)
        return to_target(env, q.argmax(1), q[:, UP] - q[:, HOLD])

