import pytest

from evalkit.stats import (
    bootstrap_ci,
    cohens_kappa,
    paired_bootstrap_diff,
    sign_test_p,
    wilson_interval,
)


def test_wilson_at_the_extremes():
    low, high = wilson_interval(12, 12)
    assert low == pytest.approx(0.7575, abs=0.01)
    assert high == pytest.approx(1.0)
    low, high = wilson_interval(0, 12)
    assert low == pytest.approx(0.0, abs=1e-9)
    assert high == pytest.approx(0.2425, abs=0.01)


def test_wilson_with_no_data_is_uninformative():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_bootstrap_edge_cases():
    assert bootstrap_ci([]) == (0.0, 0.0)
    assert bootstrap_ci([0.5]) == (0.5, 0.5)
    low, high = bootstrap_ci([0.97] * 12)
    assert low == pytest.approx(0.97) and high == pytest.approx(0.97)


def test_bootstrap_is_seeded_and_brackets_the_mean():
    values = [1, 2, 3, 4, 5, 6]
    assert bootstrap_ci(values, seed=3) == bootstrap_ci(values, seed=3)
    low, high = bootstrap_ci(values)
    assert low <= 3.5 <= high


def test_paired_diff():
    assert paired_bootstrap_diff([1, 1, 1], [0, 0, 0]) == (1.0, 1.0, 1.0)
    assert paired_bootstrap_diff([1, 2], [1, 2]) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1], [1, 2])


def test_sign_test():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(0, 2) == pytest.approx(0.5)
    assert sign_test_p(5, 0) == pytest.approx(0.0625)
    assert sign_test_p(3, 3) == 1.0


def test_kappa():
    assert cohens_kappa(2, 0, 0, 2) == 1.0
    assert cohens_kappa(1, 1, 1, 1) == pytest.approx(0.0)
    assert cohens_kappa(20, 5, 10, 15) == pytest.approx(0.4)
    assert cohens_kappa(0, 0, 0, 0) == 0.0
    assert cohens_kappa(4, 0, 0, 0) == 1.0
    assert cohens_kappa(0, 2, 2, 0) < 0
