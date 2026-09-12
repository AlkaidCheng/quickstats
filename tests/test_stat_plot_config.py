"""Tests for StatPlotConfig's measured axis."""
import pytest

from quickstats.plots.stat_plot_config import (
    AverageLineH, AverageLineV, StatAxis, StatPlotConfig, StdBandH, StdBandV,
)


def _vertical_mean_line(**kwargs):
    return StatPlotConfig(['mean'], 'axvline', {'x': lambda q: q['mean']},
                          **kwargs)


class TestMeasuredAxis:
    """The axis a configuration measures along is set at construction."""

    def test_the_default_measures_y(self):
        assert _vertical_mean_line().measured_axis is StatAxis.Y

    def test_the_argument_takes_the_enum(self):
        config = _vertical_mean_line(measured_axis=StatAxis.X)
        assert config.measured_axis is StatAxis.X

    @pytest.mark.parametrize('name', ['x', 'X'])
    def test_the_argument_takes_the_axis_name(self, name):
        assert _vertical_mean_line(measured_axis=name).measured_axis is StatAxis.X

    def test_an_unknown_axis_is_refused(self):
        with pytest.raises(ValueError, match='StatAxis'):
            _vertical_mean_line(measured_axis='z')

    def test_the_argument_is_keyword_only(self):
        with pytest.raises(TypeError):
            StatPlotConfig(['mean'], 'axvline', {}, None, None, StatAxis.X)

    def test_an_instance_setting_leaves_the_class_default(self):
        _vertical_mean_line(measured_axis='x')
        assert StatPlotConfig.MEASURED_AXIS is StatAxis.Y
        assert _vertical_mean_line().measured_axis is StatAxis.Y

    @pytest.mark.parametrize('config, axis', [
        (AverageLineH, StatAxis.Y),
        (StdBandH, StatAxis.Y),
        (AverageLineV, StatAxis.X),
        (StdBandV, StatAxis.X),
    ])
    def test_the_preconfigured_measures_keep_their_axis(self, config, axis):
        assert config().measured_axis is axis
