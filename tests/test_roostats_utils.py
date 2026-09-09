"""Tests for the quickstats.utils.roostats_utils readers."""
from quickstats.concepts import HypoTestInverterData


class TestHypoTestInverterDataReader:
    """get_hypotest_inverter_data reads a native scan result into the
    container."""

    def test_the_util_returns_the_container(self):
        from quickstats.utils.roostats_utils import get_hypotest_inverter_data
        from tests.test_hypotest_inverter_data import make_result
        data = get_hypotest_inverter_data(make_result())
        assert isinstance(data, HypoTestInverterData)
