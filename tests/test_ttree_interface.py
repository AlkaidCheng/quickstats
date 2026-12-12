"""Unit tests for quickstats.interface.root.TTree."""
import pytest

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.interface.root import TTree  # noqa: E402


class TestParseTreeFilename:

    @pytest.mark.parametrize(
        ("name", "treename", "query"),
        [
            ("data.root?#events", "events", None),
            ("data.root?#key=value", None, "#key=value"),
            ("data.root?a=b#key=value", None, "?a=b#key=value"),
        ],
        ids=["tree-name", "key-value", "query-and-key-value"],
    )
    def test_an_anchor_with_an_equals_sign_belongs_to_the_query(self, name, treename, query):
        info = TTree.parse_tree_filename(name)
        assert (info["filename"], info["treename"], info["query"]) == ("data.root", treename, query)
