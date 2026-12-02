"""Verify statistical operations retained by the frozen MedSigLIP evaluation."""

import numpy as np
import pytest

from training.dev_frozen_auc import bootstrap_auc


def test_stratified_bootstrap_is_reproducible():
    scores = np.array([-3., -1., 1., 3.])
    labels = np.array([0, 0, 1, 1])
    samples = bootstrap_auc(labels, scores, resamples=20)
    assert np.array_equal(samples, bootstrap_auc(labels, scores, resamples=20))
    assert np.all(samples == 1)


def test_nonfinite_scores_are_not_dropped():
    with pytest.raises(ValueError, match="Non-finite"):
        bootstrap_auc([0, 1], [0., float("nan")])
