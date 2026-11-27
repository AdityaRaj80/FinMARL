"""Small, auditable news heads fitted only on a fold's permitted training rows."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from aegis.news import EVENTS


class ImpactHead:
    """Observational five-session beta-adjusted log reaction, not a causal effect.

    The frozen projected CLS vector, issuer, event category, novelty and past
    volatility/beta explain the target. Event categories are rule-assisted labels.
    """

    def __init__(self, tickers, embedding_columns, alpha=1000):
        self.tickers, self.embedding_columns, self.alpha = tickers, embedding_columns, alpha

    def design(self, frame):
        numeric = frame[[*self.embedding_columns, "novel", "vol_21", "beta"]].to_numpy(float)
        issuer = (frame.ticker.to_numpy()[:, None] == np.array(self.tickers)[None, :]).astype(float)
        event = (frame.event.to_numpy()[:, None] == np.array(EVENTS)[None, :]).astype(float)
        return np.column_stack([numeric, issuer, event])

    def fit(self, frame):
        x = self.design(frame)
        y = frame.impact_target.to_numpy()
        self.scaler = StandardScaler().fit(x)
        # Equal total weight for each ticker/session despite multiple articles.
        weight = 1 / frame.groupby(["date", "ticker"]).date.transform("size").to_numpy()
        self.model = Ridge(alpha=self.alpha).fit(self.scaler.transform(x), y, sample_weight=weight)
        residual = y - self.model.predict(self.scaler.transform(x))
        self.uncertainty = float(np.sqrt(np.average(residual ** 2, weights=weight)))
        return self

    def predict(self, frame):
        return self.model.predict(self.scaler.transform(self.design(frame)))


class FusionHead:
    """Linear mean/log-variance corrections to a frozen TFT forecast.

    This is late fusion, not end-to-end news-conditioned TFT training. The same
    price-only adaptation is fitted for the no-news control.
    """

    def __init__(self, columns, alpha=1000):
        self.columns, self.alpha = columns, alpha

    def fit(self, frame):
        x = frame[self.columns].to_numpy(float)
        self.lower, self.upper = np.quantile(x, [0.005, 0.995], axis=0)
        self.scaler = StandardScaler().fit(np.clip(x, self.lower, self.upper))
        z = self.scaler.transform(np.clip(x, self.lower, self.upper))
        self.mean_model = Ridge(alpha=self.alpha).fit(z, frame.y_ret_5 - frame.tft_mu)
        self.var_model = Ridge(alpha=self.alpha).fit(z, np.log(frame.y_rv_5.clip(lower=1e-8)) - np.log(frame.tft_rv))
        fit_rv = frame.tft_rv.to_numpy() * np.exp(np.clip(self.var_model.predict(z), -3, 3))
        self.variance_factor = float(frame.y_rv_5.clip(lower=1e-8).mean() / fit_rv.mean())
        return self

    def predict(self, frame):
        z = self.scaler.transform(np.clip(frame[self.columns].to_numpy(float), self.lower, self.upper))
        factor = np.exp(np.clip(self.var_model.predict(z), -3, 3)) * self.variance_factor
        return dict(mu=frame.tft_mu.to_numpy() + self.mean_model.predict(z),
                    rv=frame.tft_rv.to_numpy() * factor,
                    sigma=frame.tft_sigma.to_numpy() * np.sqrt(factor), nu=frame.tft_nu.to_numpy())
