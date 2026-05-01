import numpy as np
from feature_extractor import compute_entropy_features


def test_entropy_output_shape():
    epoch = np.random.randn(8, 512).astype(np.float32)
    feats = compute_entropy_features(epoch, mse_scales=5)
    assert feats.shape == (7,)   # 5 MSE + FuzzyEn + PermEn


def test_entropy_deterministic():
    rng = np.random.default_rng(42)
    epoch = rng.standard_normal((8, 512)).astype(np.float32)
    f1 = compute_entropy_features(epoch)
    f2 = compute_entropy_features(epoch)
    np.testing.assert_array_equal(f1, f2)
