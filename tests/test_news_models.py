import numpy as np
import pandas as pd

from aegis.news_models import FusionHead, ImpactHead


def test_fusion_training_is_frozen_when_future_targets_change():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(dict(x=rng.normal(size=150), tft_mu=0.0, tft_rv=0.001, tft_sigma=0.03, tft_nu=6.,
                              y_ret_5=rng.normal(0, 0.03, 150), y_rv_5=rng.uniform(0.0001, 0.002, 150)))
    model = FusionHead(['x']).fit(frame.iloc[:100])
    before = model.predict(frame.iloc[100:])
    frame.loc[100:, ['y_ret_5', 'y_rv_5']] = 10000
    after = model.predict(frame.iloc[100:])
    np.testing.assert_array_equal(before['mu'], after['mu'])
    np.testing.assert_array_equal(before['rv'], after['rv'])
    assert (before['sigma'] > 0).all() and (before['rv'] > 0).all()
    np.testing.assert_allclose(before['sigma'] ** 2 / 0.03 ** 2, before['rv'] / 0.001)


def test_impact_prediction_never_reads_reaction_labels():
    frame = pd.DataFrame(dict(ticker=['A', 'B'] * 50, event='earnings', novel=True, vol_21=0.02, beta=1.,
        date=pd.date_range('2020-01-01', periods=100), emb_0=np.linspace(-1, 1, 100), impact_target=np.linspace(-.03, .03, 100)))
    model = ImpactHead(['A', 'B'], ['emb_0'], alpha=1.).fit(frame.iloc[:70])
    a = model.predict(frame.iloc[70:])
    frame.loc[70:, 'impact_target'] = np.nan
    np.testing.assert_array_equal(a, model.predict(frame.iloc[70:]))
