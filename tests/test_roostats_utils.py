"""Tests for reading and processing RooStats results."""
import gc
from typing import Any

import pytest

from quickstats.concepts import HypoTestInverterData


class TestHypoTestInverterDataReader:
    """get_hypotest_inverter_data reads a native scan result into the
    container."""

    def test_the_util_returns_the_container(self):
        from quickstats.utils.roostats_utils import get_hypotest_inverter_data
        from tests.test_hypotest_inverter_data import make_result
        data = get_hypotest_inverter_data(make_result())
        assert isinstance(data, HypoTestInverterData)


def test_processed_result_owns_toy_distributions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native distributions must live exactly as long as the processed result."""
    ROOT = pytest.importorskip("ROOT")
    from quickstats.utils.roostats_utils import process_hypotest_results
    from tests.test_hypotest_data import make_result

    source = make_result(null=[1.0, 3.0], alt=[2.0, 4.0])
    distribution_type = ROOT.RooStats.SamplingDistribution
    initialize = distribution_type.__init__
    distribution_refs = []

    def track_distribution(sample: Any, *args: object) -> None:
        initialize(sample, *args)
        # Passing a pointer to TRef can change PyROOT ownership on ROOT 6.34.
        owned = sample.__python_owns__
        distribution_refs.append(ROOT.TRef(sample))
        ROOT.SetOwnership(sample, owned)

    monkeypatch.setattr(distribution_type, "__init__", track_distribution)
    result = process_hypotest_results([source])
    gc.collect()

    # Check the native references before dereferencing potentially stale pointers.
    assert len(distribution_refs) == 2
    assert all(ref.GetObject() for ref in distribution_refs)
    assert list(result.GetNullDistribution().GetSamplingDistribution()) == [1.0, 3.0]
    assert list(result.GetAltDistribution().GetSamplingDistribution()) == [2.0, 4.0]

    del result
    gc.collect()
    assert not any(ref.GetObject() for ref in distribution_refs)
