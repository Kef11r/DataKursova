import numpy as np
import pytest
import torch

from airthreat.columns import FEATURE_COLUMNS
from airthreat.config import FeatureSpec
from airthreat.models.mf import fcm_init, grid_centers, init_sigmas, inv_softplus, sigma_from_raw
from airthreat.models.preprocess import FeaturePipeline, forward_transform, inverse_transform
from tests.model_helpers import synthetic_frame


def test_forward_transform_kinds():
    log_spec = FeatureSpec(transform="log10", offset=10.0, clip=(0, 50_000))
    assert forward_transform([90.0, -5.0], log_spec).tolist() == pytest.approx([2.0, 1.0])
    sym = FeatureSpec(transform="symlog", clip=(-1500, 1500))
    assert forward_transform([-99.0, 0.0, 9.0], sym).tolist() == pytest.approx([-2.0, 0.0, 1.0])
    lin = FeatureSpec(transform="linear", clip=(0, 1))
    assert forward_transform([2.0, 0.5], lin).tolist() == [1.0, 0.5]


@pytest.mark.parametrize("transform", ["log10", "symlog", "linear"])
def test_inverse_transform_roundtrip(transform):
    spec = FeatureSpec(transform=transform, offset=1.0, clip=(-100, 100) if transform != "log10" else (0, 100))
    x = np.array([0.0, 3.0, 42.0])
    np.testing.assert_allclose(inverse_transform(forward_transform(x, spec), spec), x, atol=1e-9)


def test_pipeline_scales_to_unit_interval(cfg):
    df = synthetic_frame(2000, 1)
    pipe = FeaturePipeline(cfg.experiment.features).fit(df)
    X = pipe.transform(df)
    assert X.shape == (2000, len(FEATURE_COLUMNS)) and X.dtype == np.float32
    assert X.min() >= 0.0 and X.max() <= 1.0
    assert pipe.names == FEATURE_COLUMNS
    assert pipe.inverse("cpa_km", 0.0) == pytest.approx(np.quantile(df.cpa_km, 0.01))


def test_pipeline_constant_feature_uses_clip_bounds(cfg):
    df = synthetic_frame(500, 2).assign(track_quality=1.0)
    pipe = FeaturePipeline(cfg.experiment.features).fit(df)
    i = FEATURE_COLUMNS.index("track_quality")
    assert (pipe.lo[i], pipe.hi[i]) == (0.0, 1.0)
    assert np.isfinite(pipe.transform(df)).all()


def test_pipeline_rejects_nan(cfg):
    df = synthetic_frame(100, 3)
    pipe = FeaturePipeline(cfg.experiment.features).fit(df)
    df.loc[5, "speed_mps"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        pipe.transform(df)


def test_pipeline_dict_roundtrip(cfg):
    df = synthetic_frame(300, 4)
    pipe = FeaturePipeline(cfg.experiment.features).fit(df)
    again = FeaturePipeline.from_dict(pipe.to_dict())
    np.testing.assert_array_equal(again.transform(df), pipe.transform(df))


def test_grid_centers_and_sigmas():
    u = np.linspace(0, 1, 1001)
    np.testing.assert_allclose(grid_centers(u, 3), [0.1, 0.5, 0.9])
    np.testing.assert_allclose(grid_centers(np.zeros(100), 2), [0.1, 0.9])  # злиплі квантилі
    np.testing.assert_allclose(init_sigmas([0.1, 0.5, 0.9]), [0.2, 0.2, 0.2])
    np.testing.assert_allclose(init_sigmas([0.1, 0.12]), [0.05, 0.05])
    assert init_sigmas([0.4]).tolist() == [0.25]


def test_inv_softplus_roundtrip():
    s = np.array([0.05, 0.2, 0.5])
    np.testing.assert_allclose(sigma_from_raw(inv_softplus(s)).numpy(), s, rtol=1e-5)


def test_fcm_init_shapes():
    X = np.random.default_rng(0).random((400, 3))
    centers, sigmas = fcm_init(X, 5, seed=1)
    assert centers.shape == (5, 3) and sigmas.shape == (5, 3)
    assert (sigmas >= 0.05).all() and (sigmas <= 0.5).all()
    with pytest.raises(ValueError):
        fcm_init(X[:3], 5, seed=1)


def test_torch_is_deterministic_on_cpu():
    torch.manual_seed(0)
    a = torch.rand(3)
    torch.manual_seed(0)
    assert torch.equal(a, torch.rand(3))
