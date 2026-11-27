"""Causal scale calibration and model-implied log-return Sharpe estimates."""

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass(frozen=True)
class ScaleCalibration:
    multiplier: float = 1.0
    rows: int = 0

    @classmethod
    def fit(cls, y, mu, scale, nu):
        y, mu, scale, nu = np.broadcast_arrays(y, mu, scale, nu)
        if not (np.isfinite([y, mu, scale, nu]).all() and (scale > 0).all() and (nu > 2).all()):
            raise ValueError("Calibration requires finite observations, positive scales and nu > 2")
        if not y.size:
            return cls()
        objective = lambda z: -stats.t.logpdf(y, df=nu, loc=mu, scale=scale * np.exp(z)).mean()
        result = optimize.minimize_scalar(objective, bounds=(np.log(0.25), np.log(4.0)), method="bounded")
        if not result.success:
            raise RuntimeError("Scale calibration did not converge")
        return cls(float(np.exp(result.x)), y.size)


def student_std(scale, nu):
    """Student-t scale is not its standard deviation."""
    scale, nu = np.broadcast_arrays(scale, nu)
    if not (np.isfinite(scale).all() and np.isfinite(nu).all() and (scale > 0).all() and (nu > 2).all()):
        raise ValueError("Positive finite scale and finite nu > 2 required")
    return scale * np.sqrt(nu / (nu - 2))


def expected_sharpe(mu, scale, nu, rf_log_return, cost_bps=5.0, horizon=5):
    """Annualised, cost-adjusted log-return ranking estimate; never realised P&L.

    A Student-t log-return has no finite exp moment, so this is explicitly a
    log-return approximation, not an expected arithmetic-return guarantee.
    cost_bps is per side. The same fee is paid on entry and exit.
    """
    if not 0 <= cost_bps < 10000 or horizon <= 0:
        raise ValueError("Invalid cost or horizon")
    round_trip_log_cost = -2 * np.log1p(-cost_bps / 10000)
    return (np.asarray(mu) - np.asarray(rf_log_return) - round_trip_log_cost) / student_std(scale, nu) * np.sqrt(252 / horizon)
