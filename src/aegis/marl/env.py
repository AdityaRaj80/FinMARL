"""Weekly replay environment for two agents that share one budget: an evidence agent and a risk allocator.

Each decision (after the close, every 5 sessions) has two internal steps:
  1. evidence: per stock, skip or check (a point-in-time RAG company check, precomputed). Checks cost
     COSTS.tool each, at most COSTS.budget per decision, and are allowed only through the attribution gate.
  2. allocate: per stock, a target weight. A name can only be bought with fresh, valid evidence.
Trades run through the same session-by-session book as aegis.backtest.simulate (next open, turnover cap,
costs), and an episode's decisions replay exactly through aegis.paper.run, which also writes the ledger.

Reward per decision, in NAV units:
  excess log return (net of trading costs) - drawdown * increase in drawdown - turnover * trading cost
  - tool * checks - false_alert * throttled requests
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from aegis.paper import LIMITS, Decision, enforce

ROOT = Path(__file__).resolve().parents[3]
MARL = ROOT / "data" / "marl"
EPS = 1e-9
STEP = 0.05          # the allocator's small step, a third of the name cap
FRESH = 2            # a valid check supports buying at this decision and the next one
NEWS_Z = 2.0         # gate: a highly unusual number of new stories
DRIFT = 0.005        # gate: the 5-session forecast moved this much since the last check
Z = 1.645            # as scripts/run_replay.py


@dataclass(frozen=True)
class Costs:
    cost_bps: float = LIMITS.min_cost_bps
    tool: float = 0.5e-4        # NAV fraction per evidence check (0.5 bp)
    budget: int = 8             # checks per decision
    false_alert: float = 1e-4   # per throttled repeat request
    drawdown: float = 0.5       # lambda on the increase in drawdown
    turnover: float = 1.0       # lambda on trading cost, on top of the cost already in the NAV


COSTS = Costs()
ROUND_TRIP = -2 * np.log1p(-COSTS.cost_bps / 1e4)
E_FEATURES = ["mu", "sd", "lcb", "rank", "held", "sector", "gross", "news", "news_z", "fresh", "last_conflict",
              "since_check", "gate", "eligible", "drawdown"]
A_FEATURES = E_FEATURES + ["checked", "valid", "conf", "recent", "conflicts", "contradicted", "buyable", "used"]
G_FEATURES = ["gross", "cash", "drawdown", "eligible", "last_return"]


@dataclass
class Market:
    sessions: pd.DatetimeIndex
    tickers: list
    sector: dict
    opens: np.ndarray      # (S, N) adjusted opens
    rf: np.ndarray         # (S,) cash return from each session's open to the next
    dec: np.ndarray        # (K,) session index of each decision
    mu: np.ndarray         # (K, N) bag mean of the 5-session log return
    sd: np.ndarray         # (K, N) bag spread
    lcb: np.ndarray        # (K, N) mu - z * sd - risk-free - round-trip cost
    news: np.ndarray       # (K, N) own stories in the last 5 sessions
    news_z: np.ndarray     # (K, N) against the trailing 63 sessions
    ev: dict               # name -> (K, N): valid, conf, recent, conflicts, contradicted
    chunks: np.ndarray     # (K, N) json lists of chunk ids

    @property
    def years(self):
        return self.sessions[self.dec].year.to_numpy()

    def outcome_end(self, k):
        """Session index of the final open used to realize decision k's reward."""
        return int(self.dec[k + 1]) if k + 1 < len(self.dec) else len(self.sessions) - 1

    def window(self, year_from, year_to):
        """A contiguous range of decisions whose entire realized outcomes are in the years.

        A December decision can realize its reward at a January open. Drop that
        decision rather than training or evaluating on prices beyond the cutoff.
        The final archive decision uses the last available session as its end;
        a decision at that session itself has no realizable outcome.
        """
        if year_from > year_to:
            raise ValueError("window start year must not exceed its end year")
        end = np.array([self.outcome_end(i) for i in range(len(self.dec))], dtype=int)
        ends_in_range = self.sessions[end].year.to_numpy() <= year_to
        k = np.flatnonzero((self.years >= year_from) & (self.years <= year_to)
                           & ends_in_range & (end > self.dec))
        if not len(k):
            raise ValueError(f"no complete decision outcomes in {year_from}-{year_to}")
        if len(k) > 1 and not np.all(np.diff(k) == 1):
            raise ValueError("decision outcomes must form a contiguous window")
        return int(k[0]), len(k)

    @classmethod
    def load(cls, root=MARL):
        from aegis.data import load_prices, load_riskfree, universe
        fc = pd.read_parquet(root / "forecasts.parquet")
        meta = json.loads((root / "meta.json").read_text())
        u = universe()
        tickers = [t for ts in u["universe"].values() for t in ts]
        sector = {t: s for s, ts in u["universe"].items() for t in ts}
        sessions = pd.DatetimeIndex(sorted(fc.date.unique()))
        px = load_prices()
        opens = px[px.ticker.isin(tickers)].pivot(index="date", columns="ticker", values="adj_open").loc[sessions, tickers]
        rf = load_riskfree()
        dates = pd.DatetimeIndex(meta["decisions"])
        dec = sessions.get_indexer(dates)
        grid = lambda f, col: f.pivot(index=f.columns[0], columns="ticker", values=col).reindex(index=dates, columns=tickers)  # noqa: E731
        mu, sd = (grid(fc[["date", "ticker", c]], c).to_numpy() for c in ("mu", "sd"))
        rf_log = np.log1p(rf.rf_annual.reindex(dates).to_numpy() * 7 / 365)[:, None]
        news = pd.read_parquet(root / "news.parquet")
        e = pd.read_parquet(root / "evidence.parquet")
        g = lambda col: grid(e[["session", "ticker", col]], col).to_numpy()  # noqa: E731
        valid = (g("contradicted") == 0) & ~g("suspicious").astype(bool) & (g("n_items") > 0)
        ev = dict(valid=valid.astype(float), conf=np.nan_to_num(g("mean_conf")), recent=g("n_recent").astype(float),
                  conflicts=g("conflicts").astype(float), contradicted=(g("contradicted") > 0).astype(float))
        return cls(sessions, tickers, sector, opens.to_numpy(float), rf.rf_period.reindex(sessions).to_numpy(float),
                   dec, mu, sd, mu - Z * sd - rf_log - ROUND_TRIP,  # the Step 5 replay's signal
                   grid(news[["session", "ticker", "news_5"]], "news_5").to_numpy(float),
                   grid(news[["session", "ticker", "news_z"]], "news_z").to_numpy(float), ev, g("chunk_ids"))


class Env:
    """One episode = consecutive decisions. Call evidence_obs, check, alloc_obs, trade in that order."""

    def __init__(self, m: Market, costs: Costs = COSTS, record=True):
        self.m, self.c, self.record = m, costs, record
        self.n = len(m.tickers)
        codes = {s: i for i, s in enumerate(sorted(set(m.sector.values())))}
        self.sec = np.array([codes[m.sector[t]] for t in m.tickers])

    def limit(self, target):
        """aegis.backtest.apply_limits in numpy: clip names, then scale down any sector over its cap."""
        w = np.minimum(np.asarray(target, float), LIMITS.max_name)
        total = np.bincount(self.sec, w, minlength=self.sec.max() + 1)
        scale = np.minimum(1.0, LIMITS.max_sector / np.where(total > 0, total, 1.0))
        return w * scale[self.sec]

    def legal(self, target):
        t = np.asarray(target, float)
        return bool(np.isfinite(t).all() and (t >= 0).all() and t.sum() <= LIMITS.max_gross + EPS
                    and np.allclose(self.limit(t), t, rtol=0, atol=EPS))

    # -- episode state --
    def reset(self, start=0, length=None):
        self.k0 = self.k = start
        self.end = len(self.m.dec) if length is None else min(len(self.m.dec), start + length)
        self.w = np.zeros(self.n)          # weights after the latest open
        self.goal = None
        self.nav = self.peak = 1.0
        self.last_check = np.full(self.n, -10**6)
        self.last_conflict = np.zeros(self.n, bool)
        self.mu_at_check = np.zeros(self.n)
        self.last_return = 0.0
        self.valid = np.zeros(self.n, bool)
        self.decisions, self.navs, self.costs_paid, self.log = [], [], [], []
        self.phase = "evidence"
        return self.evidence_obs()

    @property
    def done(self):
        return self.k >= self.end

    def _signal(self):
        k = self.k
        mu, sd, lcb = (np.nan_to_num(a[k]) for a in (self.m.mu, self.m.sd, self.m.lcb))
        has = np.isfinite(self.m.mu[k])
        order = np.argsort(np.argsort(-np.where(has, lcb, -np.inf)))
        return mu, sd, lcb, has, order / max(self.n - 1, 1)

    def gate(self):
        """Attribution gate: a check needs a material reason (spec §3.8)."""
        k = self.k
        mu, _, lcb, has, _ = self._signal()
        held = self.w > EPS
        pre_trade = has & (lcb > 0) & (self.w < LIMITS.max_name - EPS)           # support for a possible buy
        new_event = np.nan_to_num(self.m.news_z[k]) >= NEWS_Z                       # unusual new event
        disagreement = held & self.last_conflict                                    # earlier sources disagreed
        drift = held & has & (np.abs(mu - self.mu_at_check) > DRIFT) & (self.last_check > -10**6)
        return pre_trade | new_event | disagreement | drift

    def fresh(self):
        return self.k - self.last_check < FRESH

    def _common(self):
        k = self.k
        mu, sd, lcb, has, rank = self._signal()
        sector_w = np.bincount(self.sec, self.w, minlength=self.sec.max() + 1)[self.sec]
        dd = 1 - self.nav / self.peak
        cols = [mu * 100, sd * 100, lcb * 100, rank, self.w / LIMITS.max_name, sector_w / LIMITS.max_sector,
                np.full(self.n, self.w.sum()), np.log1p(np.nan_to_num(self.m.news[k])) / 3,
                np.clip(np.nan_to_num(self.m.news_z[k]), -3, 5) / 3, self.fresh(), self.last_conflict,
                np.minimum(self.k - self.last_check, 10) / 10, self.gate(),
                np.full(self.n, (has & (lcb > 0)).mean()), np.full(self.n, dd)]
        return np.column_stack(cols).astype(np.float32)

    def evidence_obs(self):
        assert self.phase == "evidence"
        self._e = self._common()
        return self._e

    def check(self, request, priority=None):
        """Run the allowed checks, at most budget of them by priority. Returns (granted, throttled)."""
        assert self.phase == "evidence"
        k = self.k
        request = np.asarray(request, bool)
        allowed = request & self.gate()
        throttled = allowed & self.fresh()            # a repeat while the last check still counts
        allowed &= ~throttled
        if allowed.sum() > self.c.budget:
            p = np.nan_to_num(self.m.lcb[k]) if priority is None else np.asarray(priority, float)
            p = np.where(allowed, p, -np.inf)
            keep = np.argsort(-p, kind="stable")[: self.c.budget]
            allowed = np.zeros(self.n, bool)
            allowed[keep] = True
        self.granted, self.throttled = allowed, throttled
        self.last_check = np.where(allowed, k, self.last_check)
        conflict = (self.m.ev["conflicts"][k] > 0) | (self.m.ev["contradicted"][k] > 0)
        self.last_conflict = np.where(allowed, conflict, self.last_conflict)
        self.mu_at_check = np.where(allowed, np.nan_to_num(self.m.mu[k]), self.mu_at_check)
        self.valid = np.where(allowed, self.m.ev["valid"][k] > 0, self.valid)
        self.phase = "allocate"
        return allowed, throttled

    def buyable(self):
        """Fresh valid evidence and a forecast: the Step 5 fail-safes, per name."""
        return self.fresh() & self.valid & np.isfinite(self.m.mu[self.k])

    def alloc_obs(self):
        assert self.phase == "allocate"
        k, g = self.k, self.granted
        extra = [g, g * self.m.ev["valid"][k], g * self.m.ev["conf"][k], g * self.m.ev["recent"][k] / 8,
                 g * self.m.ev["conflicts"][k] / 8, g * self.m.ev["contradicted"][k], self.buyable(),
                 np.full(self.n, g.sum() / self.c.budget)]
        self._a = np.column_stack([self._e, *extra]).astype(np.float32)
        return self._a

    def global_state(self):
        _, _, lcb, has, _ = self._signal()
        return np.array([self.w.sum(), 1 - self.w.sum(), 1 - self.nav / self.peak, (has & (lcb > 0)).mean(),
                         self.last_return * 100], np.float32)

    def trade(self, target):
        """Trade to the target from the next open until the next decision. Returns the reward."""
        assert self.phase == "allocate"
        m, k, c = self.m, self.k, self.c
        target = np.asarray(target, float)
        if self.legal(target):  # the fast path; anything else goes through the paper engine's own repair
            w, breaches = target, []
        else:
            w, breaches = enforce(pd.Series(target, index=m.tickers), m.sector)
            w = w.reindex(m.tickers).to_numpy()
        no_buy = ~self.buyable()
        if breaches:
            no_buy[:] = True          # a breaching proposal buys nothing, as in aegis.paper.run
        if self.record:  # the proposal, not the repair: paper.run re-checks it
            evidence = {t: json.loads(m.chunks[k, i]) for i, t in enumerate(m.tickers) if self.granted[i]}
            self.decisions.append(Decision(m.sessions[m.dec[k]], pd.Series(target, index=m.tickers),
                                           no_buy={t: ["no fresh valid evidence"] for t, b in zip(m.tickers, no_buy) if b},
                                           record=dict(evidence=evidence, checks=int(self.granted.sum()),
                                                       throttled=int(self.throttled.sum()))))
        goal = w
        s0, s1 = m.dec[k], m.outcome_end(k)
        nav0, dd0, cost, rf_log = self.nav, 1 - self.nav / self.peak, 0.0, 0.0
        for i in range(s0, s1):  # the body of aegis.backtest.simulate, one session at a time
            growth = m.opens[i + 1] / m.opens[i]
            value = (self.w * growth).sum() + (1 - self.w.sum()) * (1 + m.rf[i])
            self.w = self.w * growth / value
            self.nav *= value
            rf_log += np.log1p(m.rf[i])
            if i == s0:
                self.goal = goal
                self.goal = np.where(no_buy, np.minimum(self.goal, self.w), self.goal)
            if self.goal is not None:
                delta = self.goal - self.w
                traded = np.abs(delta).sum()
                if traded > LIMITS.max_turnover:
                    delta, traded = delta * LIMITS.max_turnover / traded, LIMITS.max_turnover
                else:
                    self.goal = None
                self.w = self.w + delta
                paid = traded * c.cost_bps / 1e4
                self.nav *= 1 - paid
                cost += paid
            self.peak = max(self.peak, self.nav)
            self.navs.append(self.nav)
        dd1 = 1 - self.nav / self.peak
        excess = np.log(self.nav / nav0) - rf_log
        checks, throttled = int(self.granted.sum()), int(self.throttled.sum())
        reward = (excess - c.drawdown * max(0.0, dd1 - dd0) - c.turnover * cost - c.tool * checks
                  - c.false_alert * throttled)
        self.last_return = float(np.exp(excess) - 1)
        self.log.append(dict(session=str(m.sessions[s0].date()), excess=float(excess), cost=cost, checks=checks,
                             throttled=throttled, reward=float(reward), gross=float(self.w.sum()),
                             breach=bool(breaches)))
        self.k += 1
        self.phase = "evidence"
        return float(reward)

    def frames(self):
        """opens, rf and decisions for replaying this episode through aegis.paper.run."""
        m = self.m
        s0, s1 = m.dec[self.k0], m.outcome_end(self.end - 1)
        idx = m.sessions[s0:s1 + 1]
        return (pd.DataFrame(m.opens[s0:s1 + 1], idx, m.tickers), pd.Series(m.rf[s0:s1 + 1], idx), self.decisions)
