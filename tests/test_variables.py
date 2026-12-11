"""Unit tests for quickstats.concepts.variables."""
from quickstats.concepts import RealVariable, RealVariableSet


class TestRealVariableSetFromDict:

    def test_the_data_of_a_set_rebuilds_it(self):
        variables = RealVariableSet(
            [RealVariable("mu", 1.0, range=(0, 2), errors=(-0.2, 0.3)),
             RealVariable("sigma", 0.5, range=(0.1, 5))],
            name="poi",
        )
        rebuilt = RealVariableSet.from_dict(variables.data, name="poi")
        assert rebuilt.name == "poi"
        assert rebuilt.data == variables.data
