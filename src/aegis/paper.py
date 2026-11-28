"""Paper trading: hard limits that can't be switched off, fail-safes, and a hash-chained decision ledger.

backtest.simulate() accepts any weights, so research benchmarks such as 100% SPY can still be scored.
Anything meant as a paper trade goes through run() instead. run() always repairs targets to LIMITS, always
caps turnover, blocks buying when a fail-safe fires, and then checks every session to confirm that no
limit was broken. LIMITS is frozen and run() has no argument that changes it.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from aegis.backtest import apply_limits, simulate
from aegis.retrieval.evidence import Ledger

EPS = 1e-9


@dataclass(frozen=True)
class Limits:
    max_name: float = 0.15
    max_sector: float = 0.40
    max_gross: float = 1.0
    max_turnover: float = 0.20   # of NAV per session, the first funding trade included
    min_cost_bps: float = 5.0    # per side


LIMITS = Limits()


class LimitBreach(RuntimeError):
    """A finished run broke a hard limit. This is a bug in the engine, never a market event."""


@dataclass
class Decision:
    session: pd.Timestamp                         # decided after this session's close, traded at the next open
    target: pd.Series                             # proposed weights by ticker
    halt: list = field(default_factory=list)      # reasons that stop all buying
    no_buy: dict = field(default_factory=dict)    # ticker -> reasons that stop buying that name
    record: dict = field(default_factory=dict)    # model versions, inputs, evidence ids: logged as given


def enforce(target, sector):
    """Repair a proposed target so it meets every hard limit. Returns (weights, breaches); any breach is a fail-safe."""
    w = pd.Series(target, dtype=float).copy()
    breaches = []
    unknown = [t for t in w.index if t not in sector]
    if unknown:
        breaches.append(f"unknown tickers {unknown}")
        w[unknown] = 0.0
    bad = ~np.isfinite(w.to_numpy())
    if bad.any():
        breaches.append(f"non-finite weights {list(w.index[bad])}")
        w[bad] = 0.0
    if (w < 0).any():
        breaches.append(f"short weights {list(w.index[w < 0])}")
        w = w.clip(lower=0.0)
    if w.sum() > LIMITS.max_gross + EPS:
        breaches.append(f"gross {w.sum():.6f} above {LIMITS.max_gross}")
        w = w * LIMITS.max_gross / w.sum()
    capped = apply_limits(w, sector, LIMITS.max_name, LIMITS.max_sector)
    over = (w - capped) > EPS
    if over.any():
        breaches.append(f"name or sector cap on {list(w.index[over])}")
    return capped, breaches


def check(res, opens, rf, no_buy, sector):
    """Recompute each session's pre-trade weights and confirm the trade stayed inside every limit."""
    px = opens.to_numpy(float)
    held = res.weights.to_numpy(float)
    nav = res.nav.to_numpy(float)
    costs = res.costs.to_numpy(float)
    turnover = res.turnover.to_numpy(float)
    returns = res.returns.to_numpy(float)
    if not all(np.isfinite(a).all() for a in (held, nav, costs, turnover, returns)):
        raise LimitBreach("non-finite simulation result")
    if (nav <= 0).any() or (costs < 0).any() or (costs >= 1).any() or (turnover < 0).any():
        raise LimitBreach("invalid NAV, cost or turnover in simulation result")
    rates = rf.to_numpy(float)
    if (not np.isfinite(px).all() or (px <= 0).any()
            or not np.isfinite(rates).all() or (rates <= -1).any()):
        raise LimitBreach("invalid price or risk-free input to simulation check")
    prev, post = held[:-1], held[1:]
    growth = px[1:] / px[:-1]
    value = (prev * growth).sum(1) + (1 - prev.sum(1)) * (1 + rates[:-1])
    pre = prev * growth / value[:, None]
    if not np.isfinite(pre).all() or not np.isfinite(value).all() or (value <= 0).any():
        raise LimitBreach("invalid pre-trade valuation")
    groups = pd.Series(sector).reindex(opens.columns).to_numpy()
    sectors = [groups == s for s in pd.unique(groups)]
    problems = []
    if (post < -EPS).any():
        problems.append("short position")
    if (post.sum(1) > LIMITS.max_gross + EPS).any():
        problems.append("gross above limit")
    if (res.turnover > LIMITS.max_turnover + EPS).any():
        problems.append("turnover above limit")
    if (post > np.maximum(pre, LIMITS.max_name) + EPS).any():
        problems.append("a name was bought above its cap")
    for m in sectors:
        if (post[:, m].sum(1) > np.maximum(pre[:, m].sum(1), LIMITS.max_sector) + EPS).any():
            problems.append("a sector was bought above its cap")
    if ((post > pre + EPS) & no_buy.to_numpy(bool)[:-1]).any():
        problems.append("a blocked name was bought")
    if problems:
        raise LimitBreach("; ".join(problems))


def _r(x):
    return round(float(x), 10)


def _weights(s):
    return {k: _r(v) for k, v in s.items() if abs(v) > EPS}


def run(decisions, opens, rf_period, sector, cost_bps=LIMITS.min_cost_bps, halts=None, ledger=None, header=None):
    """Trade decisions at the next open under LIMITS. halts: session -> reasons that stop buying on any session.

    ledger: a new, empty file. The log of a run is written once, in event order, and never appended to.
    """
    if not np.isfinite(cost_bps) or not LIMITS.min_cost_bps <= cost_bps < 1e4:
        raise ValueError(f"cost must be finite, at least {LIMITS.min_cost_bps} bps and below 10000 bps")
    px = opens.to_numpy(float)
    if not np.isfinite(px).all() or (px <= 0).any():
        raise ValueError("opens must be finite and positive; catch stale prices before a decision")
    idx, tickers = opens.index, list(opens.columns)
    sector = {t: sector[t] for t in tickers if t in sector}
    halts = {pd.Timestamp(k): list(v) for k, v in (halts or {}).items()}
    rf = rf_period.reindex(idx)
    for s in idx[rf.isna().to_numpy()]:
        halts.setdefault(s, []).append("risk-free rate missing; cash earns 0")
    rf = rf.fillna(0.0)
    if not np.isfinite(rf.to_numpy(float)).all() or (rf <= -1).any():
        raise ValueError("risk-free period returns must be finite and greater than -1")

    sessions = [pd.Timestamp(d.session) for d in decisions]
    if sorted(set(sessions)) != sessions or not set(sessions) <= set(idx):
        raise ValueError("decision sessions must be unique, sorted trading sessions")
    targets = pd.DataFrame(np.nan, index=idx, columns=tickers)
    no_buy = pd.DataFrame(False, index=idx, columns=tickers)
    logged = []
    for d, s in zip(decisions, sessions):
        w, breaches = enforce(d.target, sector)
        w = w.reindex(tickers, fill_value=0.0)
        targets.loc[s] = w.to_numpy()
        stop = list(d.halt) + [f"risk limit breached: {b}" for b in breaches]
        if stop:
            no_buy.loc[s] = True
        blocked = {t: list(r) for t, r in d.no_buy.items() if t in tickers and r}
        for t in blocked:
            no_buy.loc[s, t] = True
        logged.append((d, s, w, stop, blocked))
    for s, reasons in halts.items():
        if s in no_buy.index and reasons:
            no_buy.loc[s] = True

    res = simulate(targets, opens, rf, cost_bps, max_turnover=LIMITS.max_turnover, no_buy=no_buy)
    check(res, opens, rf, no_buy, sector)
    if ledger is not None:
        write_ledger(Path(ledger), res, rf, logged, halts, idx, cost_bps, header or {})
    return res


def write_ledger(path, res, rf, logged, halts, idx, cost_bps, header):
    if path.exists() and path.stat().st_size:
        raise FileExistsError(f"{path} already holds a run; a ledger is never rewritten or appended to")
    pos = {s: i for i, s in enumerate(idx)}
    events = []  # (session, order, record): exits, then fills at the open, then decisions at 17:00
    ids = [f"D{s.date()}" for _, s, *_ in logged]
    for k, (d, s, w, stop, blocked) in enumerate(logged):
        entry = idx[pos[s] + 1] if pos[s] + 1 < len(idx) else None
        events.append((s, 2, {"kind": "decision", "id": ids[k], "session": str(s.date()),
                              "cutoff": f"{s.date()} 17:00 America/New_York",
                              "entry_session": str(entry.date()) if entry is not None else None,
                              "proposed": _weights(pd.Series(d.target, dtype=float).fillna(0.0)), "target": _weights(w),
                              "halt": stop + halts.get(s, []), "no_buy": blocked, **d.record}))
        nxt = logged[k + 1][1] if k + 1 < len(logged) else None
        exit_ = idx[pos[nxt] + 1] if nxt is not None and pos[nxt] + 1 < len(idx) else None
        if entry is not None and exit_ is not None:
            a, b = pos[entry], pos[exit_]
            nav_exit = res.nav.iloc[b] / (1 - res.costs.iloc[b])  # before the next decision's trading cost
            ret = nav_exit / res.nav.iloc[a] - 1
            cash = float(np.prod(1 + rf.iloc[a:b].to_numpy())) - 1
            events.append((exit_, 0, {"kind": "outcome", "decision": ids[k], "entry_session": str(entry.date()),
                                      "exit_session": str(exit_.date()), "return": _r(ret), "cash_return": _r(cash),
                                      "excess_return": _r(ret - cash)}))
    current = None
    owner = {}
    for k, (_, s, *_) in enumerate(logged):
        owner[pos[s] + 1] = ids[k]
    for i, s in enumerate(idx):
        current = owner.get(i, current)
        if res.turnover.iloc[i] > 0:
            events.append((s, 1, {"kind": "fill", "decision": current, "session": str(s.date()),
                                  "weights": _weights(res.weights.iloc[i]), "turnover": _r(res.turnover.iloc[i]),
                                  "cost": _r(res.costs.iloc[i]), "nav": _r(res.nav.iloc[i])}))
    events.sort(key=lambda e: (e[0], e[1]))
    Ledger(path).extend([{"kind": "run", "limits": asdict(LIMITS), "cost_bps": cost_bps, **header},
                         *(rec for _, _, rec in events)])
