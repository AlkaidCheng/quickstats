"""Tests for General1DPlot's stats configuration, draw options and legend
registration."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from quickstats.plots import General1DPlot
from quickstats.plots.stat_plot_config import (
    AverageLineH, AverageLineV, StatPlotConfig, StdBandH, StdBandV,
)
from tests.helpers import legend_texts


def _data(scale=1.0):
    x = np.linspace(0.0, 1.0, 20)
    return pd.DataFrame({'x': x, 'y': (1.0 + 0.1 * np.sin(8 * x)) * scale})


def _mean_line():
    return AverageLineH(linestyle='--')


def _mean_lines(ax):
    return [line for line in ax.lines
            if len(line.get_ydata()) == 2
            and line.get_ydata()[0] == line.get_ydata()[1]]


def _vertical_lines(ax):
    return [line for line in ax.lines
            if len(line.get_xdata()) == 2
            and line.get_xdata()[0] == line.get_xdata()[1]]


class TestConfigureStats:
    """Statistical annotations are configured per dataset."""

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

    def test_a_band_configuration_spans_the_standard_deviation(self):
        """A configuration measuring a spread draws its own band, spanning
        the mean of the drawn column plus and minus one standard
        deviation."""
        frame = _data()
        plot = General1DPlot({'a': frame})
        plot.configure_stats([StdBandH(alpha=0.2)])
        ax = plot.draw('x', 'y')
        band, = ax.patches
        y = frame['y'].values
        assert (band.get_y(), band.get_y() + band.get_height()) == \
            pytest.approx((y.mean() - y.std(), y.mean() + y.std()))

    def test_a_vertical_line_marks_the_mean_of_x(self):
        """A vertical measure is computed from the x column, so the line
        stands at the mean of x."""
        frame = _data()
        plot = General1DPlot({'a': frame})
        plot.configure_stats([AverageLineV(linestyle='--')])
        ax = plot.draw('x', 'y')
        x = frame['x'].values
        vline, = _vertical_lines(ax)
        assert vline.get_xdata()[0] == pytest.approx(x.mean())

    def test_an_ad_hoc_vertical_measure_takes_its_axis_from_the_argument(self):
        """A configuration built with measured_axis='x' computes its
        statistics from the x column, so its line stands at the mean of x
        rather than at the default mean of y."""
        frame = _data()
        plot = General1DPlot({'a': frame})
        config = StatPlotConfig(['mean'], 'axvline', {'x': lambda q: q['mean']},
                                measured_axis='x')
        plot.configure_stats([config])
        ax = plot.draw('x', 'y')
        x, y = frame['x'].values, frame['y'].values
        assert x.mean() != pytest.approx(y.mean())
        vline, = _vertical_lines(ax)
        assert vline.get_xdata()[0] == pytest.approx(x.mean())
        assert config.quantities['mean'] == pytest.approx(x.mean())

    def test_a_vertical_band_spans_the_standard_deviation_of_x(self):
        frame = _data()
        plot = General1DPlot({'a': frame})
        plot.configure_stats([StdBandV(alpha=0.2)])
        ax = plot.draw('x', 'y')
        band, = ax.patches
        x = frame['x'].values
        assert (band.get_x(), band.get_x() + band.get_width()) == \
            pytest.approx((x.mean() - x.std(), x.mean() + x.std()))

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


class TestSingleFrameLegend:
    """A single (un-named) DataFrame registers its curve under the stable
    name 'plot', so the entry renders in the legend when labeled."""

    @pytest.mark.parametrize('options, read, expected', [
        pytest.param({'label_map': {'plot': 'my data'}},
                     legend_texts, ['my data'], id='label_map'),
        pytest.param({'styles': {'plot': {'label': 'via styles'}}},
                     legend_texts, ['via styles'], id='styles_label'),
        pytest.param({'color_map': {'plot': '#123456'}},
                     lambda ax: ax.lines[0].get_color(), '#123456',
                     id='color_map'),
    ])
    def test_the_plot_key_addresses_the_single_curve(
            self, frame, options, read, expected):
        """A store entry keyed 'plot' reaches the lone curve, whichever
        store it is written to."""
        plot = General1DPlot(frame, **options)
        ax = plot.draw('x', 'y')
        assert read(ax) == expected
        assert 'plot' in plot.legend_data.domains

    @pytest.mark.parametrize('options, expected', [
        pytest.param({}, None, id='unlabeled'),
        pytest.param({'label_map': {'plot': 'my data'}}, ['my data'],
                     id='labeled'),
    ])
    def test_the_error_band_joins_the_curves_legend_entry(
            self, frame, options, expected):
        """The band shares the curve's entry, so a labeled draw legends one
        entry and an unlabeled one renders no legend at all."""
        plot = General1DPlot(frame, **options)
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        if expected is None:
            assert ax.get_legend() is None
        else:
            assert legend_texts(ax) == expected

    def test_isolated_error_legends_curve_and_error(self, frame):
        plot = General1DPlot(frame, label_map={'plot': 'curve'},
                             config={'isolate_error_legend': True})
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        assert legend_texts(ax) == ['curve', 'error']

    def test_unlabeled_error_artist_carries_no_literal_label(self, frame):
        plot = General1DPlot(frame)
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        labels = [coll.get_label() for coll in ax.collections]
        assert '{}' not in labels
        assert all(label.startswith('_') for label in labels)


class TestMultiFrameLegend:
    """Named datasets keep their dataset-name legend keys."""

    def test_each_dataset_legends_its_curve_and_error_under_its_name(self, frame):
        """Each curve legends under its dataset name, and its error band
        takes the same name."""
        plot = General1DPlot({'a': frame, 'b': frame})
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        assert legend_texts(ax) == ['a', 'b']
        assert [coll.get_label() for coll in ax.collections] == ['a', 'b']


class TestErrorColumns:
    """Error columns named at draw time decorate the curve."""

    def test_x_errors_draw_as_error_bars(self, frame):
        """The errorbar format reads the x-error columns as positions,
        drawing one horizontal bar per point."""
        frame = frame.assign(xlo=frame['x'] - 0.2, xhi=frame['x'] + 0.2)
        plot = General1DPlot(frame, config={'error_format': 'errorbar'})
        ax = plot.draw('x', 'y', xerrloattrib='xlo', xerrhiattrib='xhi')
        container, = ax.containers
        assert container.has_xerr and not container.has_yerr
        bars = container[2][0].get_segments()
        assert [tuple(np.round(bar[:, 0], 3)) for bar in bars] == [
            (0.8, 1.2), (1.8, 2.2), (2.8, 3.2)]

    def test_the_fill_format_refuses_x_errors(self, frame):
        """The filled band has no x extent, so naming x-error columns is
        refused rather than silently dropped."""
        frame = frame.assign(xlo=frame['x'] - 0.2, xhi=frame['x'] + 0.2)
        plot = General1DPlot(frame)
        with pytest.raises(RuntimeError, match='xerr does not support'):
            plot.draw('x', 'y', xerrloattrib='xlo', xerrhiattrib='xhi')

    def test_offset_error_bands_the_line(self, frame):
        """offset_error reaches the band built from the named columns, which
        are then read as distances from the curve rather than positions."""
        frame = frame.assign(elo=[0.1] * 3, ehi=[0.2] * 3)
        plot = General1DPlot(frame)
        ax = plot.draw('x', 'y', yerrloattrib='elo', yerrhiattrib='ehi',
                       offset_error=True)
        band = ax.collections[0].get_paths()[0].vertices
        first = np.round(band[band[:, 0] == 1.0][:, 1], 3)
        assert (first.min(), first.max()) == (0.9, 1.2)


class TestDrawOptions:
    """The draw arguments reach the axes they configure."""

    def test_draw_stats_false_leaves_the_annotations_out(self):
        plot = General1DPlot({'a': _data()})
        plot.configure_stats([_mean_line()])
        assert len(_mean_lines(plot.draw('x', 'y', draw_stats=False))) == 0
        plot = General1DPlot({'a': _data()})
        plot.configure_stats([_mean_line()])
        assert len(_mean_lines(plot.draw('x', 'y'))) == 1

    def test_log_scales_apply_to_both_axes(self, frame):
        ax = General1DPlot(frame).draw('x', 'y', logx=True, logy=True)
        assert (ax.get_xscale(), ax.get_yscale()) == ('log', 'log')

    def test_explicit_limits_are_taken_verbatim(self, frame):
        """Explicit limits are not padded."""
        ax = General1DPlot(frame).draw('x', 'y', xmin=0.5, xmax=3.5,
                                       ymin=0.0, ymax=20.0)
        assert ax.get_xlim() == (0.5, 3.5)
        assert ax.get_ylim() == (0.0, 20.0)

    def test_a_registered_artist_enters_the_automatic_range(self, frame):
        """An artist outside the data widens the range, an explicit limit
        stays verbatim."""
        plot = General1DPlot(frame)
        plot.add_point(10.0, 100.0)
        ax = plot.draw('x', 'y', ymax=20.0)
        assert ax.get_xlim()[1] > 10.0
        assert ax.get_ylim()[1] == 20.0

    def test_ypad_clears_room_above_the_data(self, frame):
        tight = General1DPlot(frame).draw('x', 'y', ypad=0.0).get_ylim()
        padded = General1DPlot(frame).draw('x', 'y', ypad=0.5).get_ylim()
        assert padded[1] > tight[1]

    def test_legend_order_reorders_the_legend(self, frame):
        plot = General1DPlot({'a': frame, 'b': frame})
        ax = plot.draw('x', 'y', legend_order=['b', 'a'])
        assert legend_texts(ax) == ['b', 'a']


class TestGraphContract:
    """Each dataset is a Graph1D: the parameter is unique and finite, and
    the error columns describe a band around the value."""

    def test_a_repeated_x_is_refused(self, frame):
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match='duplicates'):
            General1DPlot({'a': frame}).draw('x', 'y')

    def test_absolute_bounds_must_enclose_the_value(self, frame):
        frame = frame.assign(lo=frame['y'] + 1.0, hi=frame['y'] + 2.0)
        with pytest.raises(ValueError, match='non-negative'):
            General1DPlot({'a': frame}).draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')

    def test_the_dataset_reads_as_a_graph(self, frame):
        frame = frame.assign(lo=frame['y'] - 1.0, hi=frame['y'] + 2.0)
        graph = General1DPlot({'a': frame}).get_dataset_data(
            'a', 'x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        assert graph.x.tolist() == sorted(frame['x'])
        assert graph.yerr[0] == pytest.approx([1.0] * len(frame))
        assert graph.yerr[1] == pytest.approx([2.0] * len(frame))


class TestStatisticsWithErrors:

    def test_a_statistic_line_matches_the_line_beside_an_error_band(self, frame):
        """A statistic drawn over a dataset with an error decoration takes the
        line's color; the paired legend handle does not get in the way."""
        frame = frame.assign(lo=frame['y'] - 0.5, hi=frame['y'] + 0.5)
        plot = General1DPlot({'a': frame}, styles={'plot': {'color': '#123456'}})
        plot.configure_stats([AverageLineH(linestyle='--')])
        ax = plot.draw('x', 'y', yerrloattrib='lo', yerrhiattrib='hi')
        dashed = [line for line in ax.lines if line.get_linestyle() == '--']
        assert len(dashed) == 1 and to_hex(dashed[0].get_color()) == '#123456'
