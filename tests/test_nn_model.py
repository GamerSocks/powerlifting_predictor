import math

import numpy as np
import pytest
import torch

from powerlifting_predictor.nn_model import (
    LiftModel,
    nll,
    predict,
    sample_above,
    total_distribution,
)

MEAN = torch.tensor([180.0, 115.0, 200.0])
STD = torch.tensor([60.0, 45.0, 60.0])


def _model(dist: str) -> LiftModel:
    torch.manual_seed(0)
    return LiftModel(n_numeric=4, cardinalities=[3, 5], target_mean=MEAN, target_std=STD, dist=dist)


def _inputs(n: int = 8):
    torch.manual_seed(1)
    return torch.randn(n, 4), torch.zeros(n, 4), torch.randint(0, 3, (n, 2))


@pytest.mark.parametrize("dist", ["normal", "studentt"])
def test_output_shapes_and_units(dist):
    d = _model(dist).eval()(*_inputs())
    assert d.loc.shape == (8, 3) and d.scale_tril.shape == (8, 3, 3)
    # An untrained network outputs values near zero, i.e. near the target mean in kg.
    assert torch.allclose(d.loc.mean(0), MEAN, atol=0.5 * STD.max().item())


def test_rejects_unknown_distribution():
    with pytest.raises(ValueError):
        _model("cauchy")


@pytest.mark.parametrize("dist", ["normal", "studentt"])
def test_total_is_sum_of_lifts(dist):
    d = _model(dist).eval()(*_inputs())
    total = total_distribution(d)
    assert torch.allclose(total.loc, d.loc.sum(1))
    cov = d.scale_tril @ d.scale_tril.transpose(-1, -2)
    assert torch.allclose(total.scale.square(), cov.sum((-1, -2)), rtol=1e-4)


@pytest.mark.parametrize("dist", ["normal", "studentt"])
def test_nll_uses_total_when_lifts_missing(dist):
    d = _model(dist).eval()(*_inputs(2))
    lifts = torch.tensor([[180.0, 110.0, 200.0], [float("nan"), 110.0, 200.0]])
    total = torch.tensor([490.0, 500.0])
    loss = nll(d, lifts, total)
    expected = -(d.log_prob(lifts[:1])[0] + total_distribution(d).log_prob(total)[1]) / 2
    assert torch.isclose(loss, expected)


def test_nll_gradients_finite_with_missing_lifts():
    model = _model("studentt")
    lifts = torch.full((8, 3), 150.0)
    lifts[0] = float("nan")
    loss = nll(model(*_inputs()), lifts, torch.full((8,), 450.0))
    loss.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())


def test_predict_normal_interval():
    d = _model("normal").eval()(*_inputs())
    out = predict(d, level=0.8)
    assert out["mean"].shape == (8, 4)
    half_width = (out["high"] - out["mean"])[:, 3]
    assert torch.allclose(half_width, 1.2816 * total_distribution(d).scale, rtol=1e-3)


def test_studentt_intervals_wider_than_normal_for_same_scale():
    d = _model("studentt").eval()(*_inputs())
    out = predict(d, level=0.8)
    z = ((out["high"] - out["mean"])[:, 3] / total_distribution(d).scale).detach()
    assert (z > 1.2816).all() and math.isfinite(z[0].item())


def test_weight_decay_skips_biases_and_df():
    from powerlifting_predictor.train import param_groups

    model = _model("studentt")
    decayed, plain = param_groups(model, 0.01)
    assert decayed["weight_decay"] == 0.01 and plain["weight_decay"] == 0.0
    assert any(p is model.raw_df for p in plain["params"])
    assert any(p is model.embeddings[0].weight for p in decayed["params"])
    assert all(p.ndim == 1 or p.ndim == 0 for p in plain["params"])
    assert len(decayed["params"]) + len(plain["params"]) == len(list(model.parameters()))


def test_sequence_model_ignores_padding_and_empty_history():
    torch.manual_seed(0)
    model = LiftModel(4, [3, 5], MEAN, STD, n_step_features=6, history_dim=8).eval()
    num, missing, cat = _inputs(3)
    seq = torch.randn(3, 5, 6)
    lengths = torch.tensor([2, 0, 5])
    base = model(num, missing, cat, seq, lengths).loc
    padded = seq.clone()
    padded[0, 2:] = 99.0  # beyond length: must be ignored
    padded[1] = 99.0  # no history: must be ignored
    assert torch.allclose(model(num, missing, cat, padded, lengths).loc, base)
    changed = seq.clone()
    changed[0, 1] += 1.0  # within length: must matter
    assert not torch.allclose(model(num, missing, cat, changed, lengths).loc[0], base[0])


def test_sequence_model_requires_sequence():
    model = LiftModel(4, [3, 5], MEAN, STD, n_step_features=6)
    with pytest.raises(AssertionError):
        model(*_inputs())


def test_calibration_hits_the_target_coverage_per_segment():
    import numpy as np
    import pandas as pd

    from powerlifting_predictor.train import INTERVAL_LEVEL, calibrate, fit_calibration

    rng = np.random.default_rng(0)
    n = 4000
    is_new = np.arange(n) % 2 == 0
    error = rng.normal(size=n) * np.where(is_new, 3.0, 1.0)  # new lifters: intervals too narrow
    part = pd.DataFrame({"TotalKg": 500.0 + error, "n_prev": np.where(is_new, 0, 2)})
    mean = torch.full((n, 4), 500.0)
    preds = {"mean": mean, "low": mean - 1.2816, "high": mean + 1.2816}  # 80% for sd 1
    calibration = fit_calibration(preds, part)
    assert calibration["new"] == pytest.approx(3.0, rel=0.1)
    assert calibration["returning"] == pytest.approx(1.0, rel=0.1)
    out = calibrate(preds, part, calibration)
    inside = (part["TotalKg"] >= out["low"][:, 3].numpy()) & (
        part["TotalKg"] <= out["high"][:, 3].numpy()
    )
    for segment in [is_new, ~is_new]:
        assert inside[segment].mean() == pytest.approx(INTERVAL_LEVEL, abs=0.01)
    assert torch.equal(out["mean"], mean)
    assert calibrate(preds, part, None) is preds


@pytest.mark.parametrize("dist_name", ["normal", "studentt"])
def test_condition_on_squat(dist_name):
    from powerlifting_predictor.nn_model import condition

    d = _model(dist_name).eval()(*_inputs(4))
    with torch.no_grad():
        squat = d.loc[:, :1] + 20.0  # a strong squat
        out = condition(d, [0], squat)
        cov = d.scale_tril @ d.scale_tril.transpose(-1, -2)
        # Bench and deadlift move by cov(lift, squat) / var(squat) per kg of squat surprise.
        expected = d.loc[:, 1:] + cov[:, 1:, 0] / cov[:, :1, 0] * 20.0
    assert torch.allclose(out["mean"][:, 0], squat[:, 0])
    assert torch.allclose(out["low"][:, 0], out["high"][:, 0])  # observed: no spread
    assert torch.allclose(out["mean"][:, 1:3], expected, rtol=1e-4)
    assert torch.allclose(out["mean"][:, 3], out["mean"][:, :3].sum(1))
    full = predict(d)
    width = lambda p: p["high"] - p["mean"]  # noqa: E731
    if dist_name == "normal":  # knowing a lift never widens the others' ranges
        assert (width(out)[:, 1:] <= width(full)[:, 1:] + 1e-4).all()


def test_condition_on_expected_values_matches_formula_and_factor():
    from powerlifting_predictor.nn_model import condition

    d = _model("normal").eval()(*_inputs(3))
    with torch.no_grad():
        out = condition(d, [0, 1], d.loc[:, :2])  # observed exactly as expected
        scaled = condition(d, [0, 1], d.loc[:, :2], factor=torch.full((3,), 2.0))
    assert torch.allclose(out["mean"][:, 2], d.loc[:, 2], atol=1e-4)
    assert torch.allclose(
        width := scaled["high"] - scaled["mean"], 2 * (out["high"] - out["mean"]), rtol=1e-4
    )
    assert width.shape == (3, 4)


@pytest.mark.parametrize("dist_name", ["normal", "studentt"])
def test_conditional_without_observations_is_the_marginal(dist_name):
    from powerlifting_predictor.nn_model import conditional

    d = _model(dist_name).eval()(*_inputs(3))
    with torch.no_grad():
        loc, scale, df = conditional(d, [], torch.empty(3, 0))
        cov = d.scale_tril @ d.scale_tril.transpose(-1, -2)
    assert torch.allclose(loc[:, :3], d.loc)
    assert torch.allclose(scale[:, :3], cov.diagonal(dim1=-2, dim2=-1).sqrt())
    assert torch.allclose(scale[:, 3], total_distribution(d).scale, rtol=1e-4)
    expected_df = math.inf if dist_name == "normal" else d.df.flatten()[0].item()
    assert df == pytest.approx(expected_df)


@pytest.mark.parametrize("dist_name", ["normal", "studentt"])
def test_conditional_matches_condition(dist_name):
    from scipy import stats

    from powerlifting_predictor.nn_model import condition, conditional

    d = _model(dist_name).eval()(*_inputs(3))
    factor = torch.tensor([1.0, 0.9, 1.2])
    with torch.no_grad():
        values = d.loc[:, :2] + torch.tensor([15.0, -5.0])
        loc, scale, df = conditional(d, [0, 1], values, factor)
        out = condition(d, [0, 1], values, level=0.8, factor=factor)
    assert torch.equal(scale[:, :2], torch.zeros(3, 2))  # observed lifts
    assert torch.allclose(loc[:, :2], values)
    if dist_name == "normal":
        assert df == math.inf
        z = float(stats.norm.ppf(0.9))
    else:
        assert df == pytest.approx(d.df.flatten()[0].item() + 2)
        z = float(stats.t.ppf(0.9, df))
    assert torch.allclose(out["mean"], loc)
    assert torch.allclose(out["low"], loc - z * scale, rtol=1e-5)
    assert torch.allclose(out["high"], loc + z * scale, rtol=1e-5)


@pytest.mark.parametrize("df", [float("inf"), 5.0])
def test_sample_above_respects_floor_and_matches_untruncated_when_floor_is_low(df):
    loc = np.array([100.0, 200.0])
    cov = np.array([[25.0, 30.0], [30.0, 100.0]])  # correlation 0.6
    rng = np.random.default_rng(0)
    low = sample_above(loc, cov, df, 0, -1e9, 200_000, rng)  # no real truncation
    assert low.mean(axis=0) == pytest.approx(loc, abs=0.1)
    assert np.corrcoef(low.T)[0, 1] == pytest.approx(0.6, abs=0.01)
    high = sample_above(loc, cov, df, 0, 110.0, 50_000, rng)  # 2 sd above the centre
    assert high[:, 0].min() >= 110.0
    assert high[:, 1].mean() > 200 + 0.6 * 10 * 2  # the correlated lift moves up too
