import copy

import matplotlib
matplotlib.use('Agg')
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from quickstats.plots import AbstractPlot, ForestPlot


def _data():
    """Forest data: a nominal column plus a symmetric uncertainty band."""
    return pd.DataFrame(
        {
            'value': [1.0, 1.2, 0.9],
            'lo': [0.2, 0.25, 0.15],
            'hi': [0.2, 0.25, 0.15],
        },
        index=['chan A', 'chan B', 'chan C'],
    )


class TestForestPlot:
    """Basic tests for ForestPlot's drawing and labelling interface."""

    @pytest.fixture
    def plot(self):
        return ForestPlot(_data())

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def _draw(self, plot, **kwargs):
        return plot.draw(nominal_column='value', error_columns=('lo', 'hi'), **kwargs)

    def test_draw_default(self, plot):
        """The plot draws with no overrides."""
        ax = self._draw(plot)
        assert [t.get_text() for t in ax.get_yticklabels()] == ['chan A', 'chan B', 'chan C']

    def test_base_label_hook_not_shadowed(self, plot):
        """The base ``label_map`` hook stays reachable on a ForestPlot.

        The legend-alias lookup must not shadow
        ``AbstractPlot._lookup_label``, which the styles/label resolvers
        call with a ``fallback`` argument.
        """
        assert ForestPlot._lookup_label is AbstractPlot._lookup_label
        assert plot._lookup_label('anything', None, True) is None

    def test_get_target_label_resolves(self):
        """``get_target_label`` resolves through the base hook."""
        plot = ForestPlot(_data(), label_map={'greeting': 'hello'})
        assert plot.get_target_label('greeting') == 'hello'
        assert plot.get_target_label('missing') is None

    def test_legend_alias_labels(self):
        """Legend aliases resolve under their ``'legend.'``-prefixed keys."""
        plot = ForestPlot(
            _data(),
            label_map={'legend.value': 'Best fit', 'legend.chan B.unc_1': 'B-only band'},
        )
        ax = self._draw(plot, legend_order=['value', 'unc_1'])
        assert plot.legend_data.get('value').label == 'Best fit'
        assert plot.legend_data.get('chan B.unc_1').label == 'B-only band'
        # an unmapped alias falls back to the alias itself
        assert plot.legend_data.get('unc_1').label == 'unc_1'
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ['Best fit', 'unc_1']

    def test_per_target_label_styling(self):
        """Per-target colours and ``label_text`` styles reach the tick labels."""
        plot = ForestPlot(
            _data(),
            color_map={'chan B.label': 'red'},
            styles_map={'chan A': {'label_text': {'fontsize': 30}}},
        )
        ax = self._draw(plot)
        by_target = {t.get_text(): t for t in ax.get_yticklabels()}
        assert by_target['chan B'].get_color() == 'red'
        assert by_target['chan A'].get_fontsize() == 30
        # an unstyled target keeps the tick-label default
        assert by_target['chan C'].get_fontsize() == plot.styles['axis']['labelsize']

    def test_no_class_state_mutation(self):
        """Drawing leaves the class-level maps untouched."""
        before = {
            name: copy.deepcopy(getattr(ForestPlot, name))
            for name in ('STYLES', 'CONFIG', 'COLOR_MAP', 'LABEL_MAP')
        }
        plot = ForestPlot(
            _data(),
            color_map={'chan B.label': 'red'},
            styles_map={'chan A': {'label_text': {'fontsize': 30}}},
        )
        self._draw(plot)
        for name, value in before.items():
            assert getattr(ForestPlot, name) == value
