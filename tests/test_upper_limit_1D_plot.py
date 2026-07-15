"""Tests for UpperLimit1DPlot's user styling channels."""
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import pytest

from quickstats.plots import UpperLimit1DPlot


@pytest.fixture
def limits():
    """Benchmark-indexed limits in the class's default column layout."""
    return pd.DataFrame(
        {"obs": [1.0, 2.0, 1.5], "0": [1.1, 1.8, 1.4],
         "-1": [0.8, 1.3, 1.0], "1": [1.5, 2.5, 1.9],
         "-2": [0.6, 1.0, 0.8], "2": [2.0, 3.2, 2.4]},
        index=["bbyy", "bbtautau", "bbbb"],
    )


def _markevery(ax):
    return [line.get_markevery() for line in ax.lines
            if line.get_markevery() is not None]


class TestMarkeveryIsOverridable:
    """markevery is a default, not a literal welded into the draw call."""

    def test_default_marks_the_central_point(self, limits):
        assert _markevery(UpperLimit1DPlot(limits).draw())[0] == [1]

    def test_user_styles_win(self, limits):
        plot = UpperLimit1DPlot(limits, styles={'plot': {'markevery': [0, 1, 2]}})
        assert _markevery(plot.draw())[0] == [0, 1, 2]

    def test_styles_map_scopes_per_target(self, limits):
        # the mapped target takes the override; the rest keep the default
        plot = UpperLimit1DPlot(
            limits, styles_map={'observed': {'plot': {'markevery': [0, 2]}}})
        marks = _markevery(plot.draw())
        assert [0, 2] in marks
        assert [1] in marks


class TestTextAndHlineAreOverridable:
    """Every draw site takes its literal as a default, not a fixed argument."""

    def test_text_transform_via_styles(self, limits):
        plot = UpperLimit1DPlot(limits, styles={'text': {'transform': None}})
        assert plot.draw() is not None

    def test_text_transform_via_styles_map(self, limits):
        plot = UpperLimit1DPlot(
            limits, styles_map={'header': {'text': {'transform': None}}})
        assert plot.draw() is not None

    def test_hline_colour_is_overridable(self, limits):
        # styles['hline'] already carries line options, so colour beside them
        # is the obvious thing to set
        import matplotlib.colors as mcolors
        plot = UpperLimit1DPlot(limits, styles={'hline': {'color': 'red'}})
        ax = plot.draw()
        dashed = [mcolors.to_hex(line.get_color()) for line in ax.lines
                  if line.get_linestyle() == '--']
        assert '#ff0000' in dashed

    def test_hline_keeps_its_default_colour(self, limits):
        import matplotlib.colors as mcolors
        ax = UpperLimit1DPlot(limits).draw()
        dashed = [mcolors.to_hex(line.get_color()) for line in ax.lines
                  if line.get_linestyle() == '--']
        assert '#ff0000' not in dashed


class TestAddReferenceLimitStyles:
    """Both style arguments are optional, and independently so."""

    @pytest.mark.parametrize('styles', [
        {},
        {'plot_styles': {'color': 'red'}},
        {'fill_styles': {'alpha': 0.2}},
        {'plot_styles': {'color': 'red'}, 'fill_styles': {'alpha': 0.2}},
    ])
    def test_style_arguments_are_optional(self, limits, styles):
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.0, xerrlo=0.1, xerrhi=0.1,
                                 label='SM', name='sm', **styles)
        assert plot.draw() is not None

    def test_without_uncertainty(self, limits):
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.0, label='SM', name='sm')
        assert plot.draw() is not None

    def test_supplied_styles_reach_the_artist(self, limits):
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.0, xerrlo=0.1, xerrhi=0.1, label='SM',
                                 name='sm', plot_styles={'linewidth': 4})
        ax = plot.draw()
        assert any(line.get_linewidth() == 4 for line in ax.lines)
