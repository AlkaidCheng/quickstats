"""Tests for General1DPlot's stats configuration and legend registration."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from quickstats.plots import General1DPlot
from quickstats.plots.stat_plot_config import AverageLineH


def _data(scale=1.0):
    x = np.linspace(0.0, 1.0, 20)
    return pd.DataFrame({'x': x, 'y': (1.0 + 0.1 * np.sin(8 * x)) * scale})


def _mean_line():
    return AverageLineH(linestyle='--')


def _mean_lines(ax):
    return [line for line in ax.lines
            if len(line.get_ydata()) == 2
            and line.get_ydata()[0] == line.get_ydata()[1]]


class TestConfigureStats:
    """Statistical annotations are configured per dataset."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_each_dataset_holds_an_independent_copy(self):
        """One configure_stats call over several datasets stores an
        independent list per dataset, not the caller's list shared by
        reference."""
        plot = General1DPlot({'a': _data(), 'b': _data(1.2)})
        configs = [_mean_line()]
        plot.configure_stats(configs, datasets=['a', 'b'], extend=False)
        assert plot.stat_configs['a'] is not plot.stat_configs['b']
        assert plot.stat_configs['a'] is not configs

    def test_extending_one_dataset_leaves_siblings_and_caller_unchanged(self):
        plot = General1DPlot({'a': _data(), 'b': _data(1.2)})
        configs = [_mean_line()]
        plot.configure_stats(configs, datasets=['a', 'b'], extend=False)
        plot.configure_stats([_mean_line()], datasets=['a'], extend=True)
        assert len(plot.stat_configs['a']) == 2
        assert len(plot.stat_configs['b']) == 1
        assert len(configs) == 1

    def test_configured_stats_draw(self):
        plot = General1DPlot({'a': _data(), 'b': _data(1.2)})
        plot.configure_stats([_mean_line()], datasets=['a', 'b'])
        ax = plot.draw('x', 'y')
        assert len(_mean_lines(ax)) == 2

    def test_the_default_selection_covers_every_dataset(self):
        """configure_stats with no datasets= configures every dataset of
        dict-form data, so the stats draw without an explicit selection."""
        plot = General1DPlot({'a': _data(), 'b': _data(1.2)})
        plot.configure_stats([_mean_line()])
        ax = plot.draw('x', 'y')
        assert len(_mean_lines(ax)) == 2

    def test_the_default_selection_survives_deferred_loading(self):
        """A default configuration made before the data is loaded applies
        to every dataset the data turns out to hold."""
        plot = General1DPlot(None)
        plot.configure_stats([_mean_line()])
        plot.load_data({'a': _data(), 'b': _data(1.2)})
        ax = plot.draw('x', 'y')
        assert len(_mean_lines(ax)) == 2

    def test_a_named_configuration_replaces_the_default_set(self):
        plot = General1DPlot(None)
        plot.configure_stats([_mean_line()])
        plot.load_data({'a': _data(), 'b': _data(1.2)})
        plot.configure_stats([_mean_line(), _mean_line()], datasets=['b'])
        ax = plot.draw('x', 'y')
        # 'a' keeps the one default line; 'b' takes its own two
        assert len(_mean_lines(ax)) == 3

    def test_drawing_without_data_is_refused(self):
        plot = General1DPlot(None)
        with pytest.raises(RuntimeError, match='no data loaded'):
            plot.draw('x', 'y')


@pytest.fixture
def frame():
    return pd.DataFrame({'x': [1.0, 2.0, 3.0],
                         'y': [1.0, 4.0, 9.0],
                         'lo': [0.9, 3.8, 8.7],
                         'hi': [1.1, 4.2, 9.3]})


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def _legend_texts(ax):
    legend = ax.get_legend()
    if legend is None:
        return []
    return [text.get_text() for text in legend.get_texts()]


class TestSingleFrameLegend:
    """A single (un-named) DataFrame registers its curve under the stable
    name 'plot', so the entry renders in the legend when labelled."""

    def test_label_map_labels_the_curve(self, frame):
        plot = General1DPlot(frame, label_map={'plot': 'my data'})
        ax = plot.draw('x', 'y')
        assert _legend_texts(ax) == ['my data']
        assert 'plot' in plot.legend_data.domains

    def test_styles_label_labels_the_curve(self, frame):
        plot = General1DPlot(frame, styles={'plot': {'label': 'via styles'}})
        ax = plot.draw('x', 'y')
        assert _legend_texts(ax) == ['via styles']

    def test_unlabelled_draw_renders_no_legend(self, frame):
        plot = General1DPlot(frame)
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        assert ax.get_legend() is None

    def test_labelled_curve_with_error_band(self, frame):
        plot = General1DPlot(frame, label_map={'plot': 'my data'})
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        assert _legend_texts(ax) == ['my data']

    def test_color_map_colors_the_curve(self, frame):
        plot = General1DPlot(frame, color_map={'plot': '#123456'})
        ax = plot.draw('x', 'y')
        assert ax.lines[0].get_color() == '#123456'

    def test_isolated_error_legends_curve_and_error(self, frame):
        plot = General1DPlot(frame, label_map={'plot': 'curve'},
                             config={'isolate_error_legend': True})
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        assert _legend_texts(ax) == ['curve', 'error']

    def test_unlabelled_error_artist_carries_no_literal_label(self, frame):
        plot = General1DPlot(frame)
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        labels = [coll.get_label() for coll in ax.collections]
        assert '{}' not in labels
        assert all(label.startswith('_') for label in labels)


class TestMultiFrameLegend:
    """Named datasets keep their dataset-name legend keys."""

    def test_datasets_legend_by_name(self, frame):
        plot = General1DPlot({'a': frame, 'b': frame})
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        assert _legend_texts(ax) == ['a', 'b']

    def test_error_inherits_dataset_label(self, frame):
        plot = General1DPlot({'a': frame})
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        assert [coll.get_label() for coll in ax.collections] == ['a']
