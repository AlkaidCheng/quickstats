"""
Tests for quickstats/components/workspaces/ws_comparer.py
"""

import pandas as pd
import pytest

pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.components.workspaces.ws_comparer import ComparisonData, WSItem  # noqa: E402


@pytest.fixture
def poi_data():
    """POI mu redefined from 1.0 to 2.0, and k found on the left only."""
    data = ComparisonData.from_WSItem(WSItem.POI)
    data.add_single(name_1="mu", definition_1="1.0")
    data.add_single(name_2="mu", definition_2="2.0")
    data.add_single(name_1="k", definition_1="0.5")
    data.process()
    return data


class TestProcessMappings:

    def test_one_to_many_mapping_is_split(self):
        data = ComparisonData()
        data.add_single(name_1="a", definition_1="x+y")
        data.add_single(name_2="b", definition_2="x")
        data.add_single(name_2="c", definition_2="y")
        data.process()
        data.process_mappings({"one_to_one": {}, "split": {"a": ["b", "c"]}, "merge": {}})
        assert sorted(data.get_df("split")["name"]) == ["a", "b", "c"]


class TestFromDataframe:
    """A comparison restored from its saved records, as from_json reads them."""

    def test_each_side_is_restored(self, poi_data):
        saved = pd.DataFrame(poi_data.df_merge.to_dict("records"))
        restored = ComparisonData.from_dataframe(WSItem.POI, saved)
        assert list(restored.df_1.columns) == ["name", "class", "definition"]
        assert sorted(restored.df_1["definition"]) == ["0.5", "1.0"]
        assert list(restored.df_2["definition"]) == ["2.0"]

    def test_restored_comparison_processes_again(self, poi_data):
        saved = pd.DataFrame(poi_data.df_merge.to_dict("records"))
        restored = ComparisonData.from_dataframe(WSItem.POI, saved)
        restored.df_merge = None
        restored.process()
        categories = dict(zip(restored.df_merge["name"], restored.df_merge["category"].astype(str)))
        assert categories == {"k": "left_only", "mu": "redefined"}
