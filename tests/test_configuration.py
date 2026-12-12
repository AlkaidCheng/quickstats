"""
Tests for quickstats/core/configuration.py
"""

from typing import Optional

from quickstats.core.configuration import ConfigComponent, ConfigScheme


class SplitConfig(ConfigScheme):
    n_splits : ConfigComponent(int, required=True, description="number of splits")
    seed : ConfigComponent(Optional[int], default=-1, description="random seed")


class TestCreate:

    def test_create_returns_the_loaded_scheme(self):
        config = SplitConfig.create({"n_splits": 5})
        assert isinstance(config, SplitConfig)
        assert config.n_splits == 5
        assert config.seed == -1
