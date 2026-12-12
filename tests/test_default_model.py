"""Unit tests for quickstats.interface.pydantic.DefaultModel."""
from quickstats.core.logger import Verbosity
from quickstats.interface.pydantic import DefaultModel


class TestFieldAssignment:

    def test_assigning_the_verbosity_updates_the_logger(self):
        model = DefaultModel(verbosity="WARNING")
        model.verbosity = "DEBUG"
        assert (model.verbosity, model.stdout.verbosity) == ("DEBUG", Verbosity.DEBUG)
