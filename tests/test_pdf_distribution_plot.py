"""Unit tests for quickstats.plots.PdfDistributionPlot.

Driven headlessly (Agg): every test renders real artists and asserts on them.
Covers the public draw paths (line / errorbar / fill / hist, blinded and not),
the per-dataset error options, the comparison panel and the draw surface
(axis arguments, annotations, the dataframe constructor).
"""
import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import is_color_like, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.container import BarContainer, ErrorbarContainer

from quickstats.concepts import Histogram1D
from quickstats.maths.histograms import HistComparisonMode
from quickstats.plots import PdfDistributionPlot, DistributionComparisonOptions, DistributionComparisonComponent
from quickstats.plots.core import ErrorDisplayFormat
from quickstats.plots.pdf_distribution_plot import PdfPlotType
from tests.helpers import legend_texts


def _data(x, y, **err):
    """A one-dataset data dict."""
    return {'A': {'x': np.asarray(x, dtype=float),
                  'y': np.asarray(y, dtype=float),
                  **{k: np.asarray(v, dtype=float) for k, v in err.items()}}}


def _make(x, y, error_format=None, **err):
    plot = PdfDistributionPlot(_data(x, y, **err))
    if error_format is not None:
        plot.set_error_options('A', display_format=error_format)
    return plot


class TestPdfDistributionPlot:

    @pytest.fixture
    def gauss(self):
        x = np.linspace(0, 10, 40)
        y = np.exp(-(x - 5) ** 2 / 2) + 0.5
        return x, y

    @pytest.fixture
    def ax(self):
        fig, ax = plt.subplots()
        yield ax
        plt.close(fig)

    def teardown_method(self):
        plt.close('all')

    # ------------------------------------------------------------------ draws

    def test_draw_line(self, gauss):
        x, y = gauss
        ax = _make(x, y).draw(plot_type='errorbar', show_error=False)
        assert any(ln.get_label() == 'A' for ln in ax.get_lines())

    def test_draw_errorbar(self, gauss):
        x, y = gauss
        ax = _make(x, y, error_format='errorbar', yerr=0.1 * np.ones_like(x)).draw()
        assert any(isinstance(c, ErrorbarContainer) for c in ax.containers)

    # ------------------------------------------------------------------- hist

    @pytest.mark.parametrize('error', [False, True], ids=['no-error', 'with-error'])
    def test_a_hist_draw_makes_one_bar_container(self, gauss, error):
        """A hist draw makes exactly one bar container, with or without error data."""
        x, y = gauss
        err = {'yerr': 0.1 * np.ones_like(x)} if error else {}
        ax = _make(x, y, error_format='errorbar' if error else None, **err).draw(plot_type='hist')
        assert sum(isinstance(c, BarContainer) for c in ax.containers) == 1

    @pytest.mark.parametrize('build, colorless', [
        (lambda x: ([1.0], [2.0]), False),
        (lambda x: (x, np.zeros_like(x)), False),
        (lambda x: ([], []), True),
    ], ids=['single-point', 'all-zero-y', 'empty'])
    def test_a_degenerate_input_still_draws(self, gauss, build, colorless):
        """A single point, an all-zero y and an empty dataset all render."""
        x, _ = gauss
        plot = _make(*build(x))
        plot.draw(plot_type='hist')
        if colorless:
            assert plot.get_drawn_color('A') is None

    def test_hist_color_is_visible_facecolor(self, gauss):
        # regression: bars' color is the facecolor; get_edgecolor() was transparent
        x, y = gauss
        plot = _make(x, y)
        plot.draw(plot_type='hist')
        color = plot.get_drawn_color('A')
        assert color is not None and color[3] > 0  # opaque

    # ------------------------------------------------------------------ blind

    def test_a_blind_range_splits_the_bars(self, gauss):
        """A blinded hist draw keeps the blinded bins out of the main bars and
        gives them a container, a color and a legend entry of their own."""
        x, y = gauss
        plain = _make(x, y)
        heights = [bar.get_height() for bar in plain.draw(plot_type='hist').containers[0]]

        plot = _make(x, y)
        ax = plot.draw(plot_type='hist', mask_condition=[4, 6])
        sideband, blind = ax.containers
        blinded = (x > 4) & (x < 6)
        assert len(sideband) + len(blind) == len(heights)
        assert [bar.get_height() for bar in sideband] == pytest.approx(y[~blinded])
        assert [bar.get_height() for bar in blind] == pytest.approx(y[blinded])
        assert to_rgb(blind[0].get_facecolor()) == to_rgb(sideband[0].get_facecolor())
        assert blind[0].get_alpha() == PdfDistributionPlot.STYLES['masked.bar']['alpha']
        assert legend_texts(ax) == ['A', 'A (masked)']
        assert plot.get_drawn_color('A') == sideband[0].get_facecolor()

    def test_the_blind_hist_entry_matches_the_line_path(self, gauss):
        """The blind entry of a hist draw is named and ordered as the line
        path names and orders its own."""
        x, y = gauss
        drawn = {}
        for plot_type in ('hist', 'errorbar'):
            plot = PdfDistributionPlot(_data(x, y), label_map={'A.masked': 'A_masked'})
            ax = plot.draw(plot_type=plot_type, mask_condition=[4, 6], show_error=False)
            drawn[plot_type] = (legend_texts(ax), list(plot.legend_order))
        assert drawn['hist'] == drawn['errorbar'] == (['A', 'A_masked'],
                                                      ['A', 'A.masked'])

    @pytest.mark.parametrize('error, blind_range, handle_shape, blind_entry', [
        (False, [4, 6], 'pair', True),
        (False, None, 'single', False),
        (True, [4, 6], None, False),
    ], ids=['blind-no-error', 'not-blind', 'blind-with-error'])
    def test_the_blind_draw_splits_only_without_error_data(
            self, gauss, ax, error, blind_range, handle_shape, blind_entry):
        """A blinded dataset splits into a handle pair and a second legend
        entry only when it carries no error data."""
        x, y = gauss
        err = {'yerr': 0.1 * np.ones_like(x)} if error else {}
        error_format = 'errorbar' if error else None
        if handle_shape is not None:
            plot = _make(x, y, error_format=error_format, **err)
            handle = plot.draw_single_data(ax, plot.data['A'], 'A',
                                           mask_condition=blind_range,
                                           show_error=False, plot_type='errorbar')
            if handle_shape == 'pair':
                assert type(handle) is tuple and len(handle) == 2
                assert all(isinstance(h, Line2D) for h in handle)
            else:
                assert isinstance(handle, Line2D)
        plot = _make(x, y, error_format=error_format, **err)
        plot.draw(mask_condition=blind_range, plot_type='errorbar', show_error=error)
        assert ('A.masked' in plot.legend_order) is blind_entry

    @pytest.mark.parametrize('plot_type', ['errorbar', 'hist'])
    @pytest.mark.parametrize('blind_range', [[-1, 11], [100, 200], [-1, 5], [5, 100]])
    def test_blind_degenerate_ranges_no_crash(self, gauss, blind_range, plot_type):
        # empty sideband(s): blind range at/over an edge of the data
        x, y = gauss
        plot = _make(x, y)
        plot.draw(mask_condition=blind_range, plot_type=plot_type, show_error=False)
        # the drawn region carries the color even when the other one is empty
        assert plot.get_drawn_color('A') is not None

    def test_a_mask_leaving_nothing_masked_adds_no_masked_entry(self, gauss):
        """A mask that leaves every point visible draws as the plain draw:
        one artist and one legend entry."""
        x, y = gauss
        for plot_type in ('errorbar', 'hist'):
            plot = _make(x, y)
            ax = plot.draw(mask_condition=[100, 200], plot_type=plot_type, show_error=False)
            assert legend_texts(ax) == ['A']
            assert list(plot.legend_order) == ['A']

    def test_a_blind_condition_selects_the_points(self, gauss):
        """A blind condition given as a predicate on (x, y) blinds exactly
        the points it selects."""
        x, y = gauss
        blinded = y > 1.0
        ax = _make(x, y).draw(plot_type='hist', mask_condition=lambda x, y: y > 1.0)
        sideband, blind = ax.containers
        assert [bar.get_height() for bar in blind] == pytest.approx(y[blinded])
        assert [bar.get_height() for bar in sideband] == pytest.approx(y[~blinded])
        assert legend_texts(ax) == ['A', 'A (masked)']

    def test_a_blind_condition_with_several_runs_draws_each_run(self, gauss):
        """Each blinded run of a curve is a dashed segment meeting the
        sideband curve midway to the points around it; every segment shares
        one color and the legend keeps one entry per region."""
        x, y = gauss

        def condition(x, y):
            return ((x > 2) & (x < 3)) | ((x > 7) & (x < 8))

        blinded = condition(x, y)
        ax = _make(x, y).draw(mask_condition=condition, show_error=False)
        solid = [line for line in ax.lines if line.get_linestyle() == '-']
        dashed = [line for line in ax.lines if line.get_linestyle() == '--']
        assert len(solid) == 3 and len(dashed) == 2
        assert len({to_hex(line.get_color()) for line in solid + dashed}) == 1
        assert sum(len(line.get_markevery()) for line in solid) == (~blinded).sum()
        first, second = np.split(np.flatnonzero(blinded), 2)
        for line, run in zip(dashed, (first, second)):
            assert line.get_xdata()[1:-1] == pytest.approx(x[run])
            assert line.get_xdata()[0] == pytest.approx((x[run[0] - 1] + x[run[0]]) / 2)
            assert line.get_xdata()[-1] == pytest.approx((x[run[-1]] + x[run[-1] + 1]) / 2)
        assert legend_texts(ax) == ['A', 'A (masked)']

    def test_a_blind_condition_reaches_the_comparison_panel(self, gauss):
        """The comparison panel leaves out the bins masked on either side:
        each dataset is masked by its own values."""
        x, y = gauss
        plot = PdfDistributionPlot(
            {'A': {'x': x, 'y': y, 'yerr': 0.1 * np.ones_like(y)},
             'B': {'x': x, 'y': y * 1.02}})
        _, ax_cmp = plot.draw(
            mask_condition=lambda x, y: y > 1.0,
            comparison_options={'components': {'reference': 'A', 'target': 'B'}})
        drawn = ax_cmp.containers[0].lines[0].get_xdata()
        masked_either = (y > 1.0) | (y * 1.02 > 1.0)
        assert drawn == pytest.approx(x[~masked_either], abs=1e-6)

    def test_a_comparison_bin_with_an_unbounded_error_is_left_out(self, gauss):
        """A bin whose comparison is finite but whose error is not has nothing
        to show and is left out of the panel, as a non-finite comparison is."""
        from quickstats.concepts import Histogram1D
        x, y = gauss
        edges = np.linspace(x[0] - 0.125, x[-1] + 0.125, x.size + 1)
        yerr = 0.1 * np.ones_like(y)
        yerr[3] = np.inf
        reference = Histogram1D(bin_content=y, bin_edges=edges, bin_errors=yerr, error_mode='sumw2')
        target = Histogram1D(bin_content=y * 1.02, bin_edges=edges, error_mode='sumw2')
        plot = _make(x, y)
        _, ax = plt.subplots()
        plot.draw_comparison(ax, reference, target, name='A')
        drawn = ax.containers[0].lines[0].get_xdata()
        assert drawn == pytest.approx(np.delete(reference.bin_centers, 3), abs=1e-6)

    def test_half_an_error_pair_is_refused_at_load(self, gauss):
        x, y = gauss
        with pytest.raises(ValueError, match='"yerrlo" and "yerrhi" must be given together'):
            PdfDistributionPlot({'A': {'x': x, 'y': y, 'yerrlo': 0.1 * np.ones_like(y)}})

    def test_a_dataset_may_be_a_graph(self, gauss):
        from quickstats.concepts import Graph1D
        x, y = gauss
        graph = Graph1D(x, y, yerr=0.1 * np.ones_like(y))
        plot = PdfDistributionPlot({'A': graph, 'B': {'x': x, 'y': y}})
        assert plot.data['A'] is graph and isinstance(plot.data['B'], Graph1D)
        assert plot.draw() is not None

    def test_a_blind_window_cuts_the_error_band(self, gauss):
        """The band of a blinded dataset stops at the blind window on either
        side instead of bridging it; the shaded boxes likewise cover the
        visible bins only."""
        x, y = gauss
        plot = _make(x, y, error_format='fill', yerr=0.1 * np.ones_like(y))
        ax = plot.draw(mask_condition=[4, 6], plot_type='errorbar')
        bands = [c for c in ax.collections if isinstance(c, PolyCollection)]
        spans = [(b.get_paths()[0].vertices[:, 0].min(), b.get_paths()[0].vertices[:, 0].max())
                 for b in bands]
        assert len(spans) == 2 and spans[0][1] <= 4.0 and spans[1][0] >= 6.0
        plot = _make(x, y, error_format='shade', yerr=0.1 * np.ones_like(y))
        ax = plot.draw(mask_condition=[4, 6], plot_type='errorbar')
        boxes = next(c for c in ax.containers if isinstance(c, BarContainer))
        assert all(not 4 < box.get_x() + box.get_width() / 2 < 6 for box in boxes)

    # ------------------------------------------------------------- error band

    @pytest.mark.parametrize('build, band', [
        (lambda x, y: (y, {'yerr': 0.1 * np.ones_like(x)}), True),
        (lambda x, y: (y, {'yerr': 0.05 * (1 + x / 10)}), True),
        (lambda x, y: (y, {'yerrlo': 0.1 * np.ones_like(x),
                           'yerrhi': 0.2 * np.ones_like(x)}), True),
        (lambda x, y: (np.zeros_like(x), {'yerr': 0.1 * np.ones_like(x)}), False),
    ], ids=['constant-yerr', 'varying-yerr', 'asymmetric-yerr', 'all-zero-y'])
    def test_an_error_band_draws_for_every_yerr_form(self, gauss, build, band):
        """Every yerr form builds the fill band from the whole array, and the
        band and its points stay one legend entry."""
        x, y = gauss
        y, err = build(x, y)
        plot = _make(x, y, error_format='fill', **err)
        ax = plot.draw()
        if band:
            assert len(ax.collections) >= 1
        assert 'A.masked' not in plot.legend_order

    # ------------------------------------------------------ color extraction

    @pytest.mark.parametrize('kw,err', [
        (dict(plot_type='errorbar', show_error=False), {}),
        (dict(plot_type='hist'), {}),
    ])
    def test_color_recorded_no_error(self, gauss, kw, err):
        x, y = gauss
        plot = _make(x, y, **err)
        plot.draw(**kw)
        assert is_color_like(plot.get_drawn_color('A'))

    @pytest.mark.parametrize('fmt', ['errorbar', 'fill'])
    def test_color_recorded_with_error(self, gauss, fmt):
        x, y = gauss
        plot = _make(x, y, error_format=fmt, yerr=0.1 * np.ones_like(x))
        plot.draw()
        assert is_color_like(plot.get_drawn_color('A'))

    # -------------------------------------------------------------- two data

    def test_two_datasets_distinct_colors(self, gauss):
        x, y = gauss
        data = {'A': {'x': x, 'y': y}, 'B': {'x': x, 'y': 0.5 * y + 0.2}}
        plot = PdfDistributionPlot(data)
        plot.draw(plot_type='errorbar', show_error=False)
        assert plot.get_drawn_color('A') != plot.get_drawn_color('B')


class TestReservedNames:

    @pytest.mark.parametrize('name', ['masked', 'comparison'])
    def test_a_suffix_or_scope_is_not_a_dataset_name(self, name):
        x = np.linspace(0, 10, 21)
        with pytest.raises(ValueError, match=f"dataset name '{name}' is reserved"):
            PdfDistributionPlot({name: {'x': x, 'y': np.exp(-x / 3) * 100}})


class TestModernizationFixes:
    """The draw-path defaults, the user-style collisions and the plot-type
    refusals."""

    def teardown_method(self):
        plt.close('all')

    def _gauss(self):
        x = np.linspace(0, 10, 40)
        y = np.exp(-(x - 5) ** 2 / 2) + 0.5
        e = 0.05 * np.ones_like(x)
        return x, y, e

    def test_draw_single_data_uses_the_errorbar_error_format_by_default(self):
        """Without error options, a dataset with errors draws as an errorbar."""
        x, y, e = self._gauss()
        plot = PdfDistributionPlot(_data(x, y, yerr=e))
        fig, ax = plt.subplots()
        handle = plot.draw_single_data(ax, _data(x, y, yerr=e)['A'], 'A')
        assert isinstance(handle, ErrorbarContainer)
        assert [type(c) for c in ax.containers] == [ErrorbarContainer]
        plt.close(fig)

    def test_the_shade_error_format_adds_a_bar_container(self):
        """The shade error format draws one bar per point beside the errorbar."""
        x, y, e = self._gauss()
        ax = _make(x, y, error_format='shade', yerr=e).draw()
        assert [type(c) for c in ax.containers] == [ErrorbarContainer, BarContainer]
        bars = ax.containers[1]
        assert len(bars) == len(x)
        assert {round(bar.get_width(), 4) for bar in bars} == {0.2564}

    def test_a_user_shade_width_reaches_the_shade_bars(self):
        """A user shade width replaces the width the shade bars default to."""
        x, y, e = self._gauss()
        plot = _make(x, y, error_format='shade', yerr=e)
        plot.styles['fill_between']['width'] = 0.1
        ax = plot.draw()
        assert {round(bar.get_width(), 4) for bar in ax.containers[1]} == {0.1}

    def test_a_user_bar_align_reaches_the_hist_bars(self):
        """A user bar alignment reaches the hist bars: align='edge' puts the
        first bar's left edge at the first x, against a centred bar by default."""
        x, y, e = self._gauss()
        edge = PdfDistributionPlot(_data(x, y, yerr=e),
                                   styles={'bar': {'align': 'edge'}})
        ax = edge.draw(plot_type='hist')
        assert round(ax.containers[0][0].get_x(), 4) == round(x[0], 4)
        plt.close('all')
        centered = PdfDistributionPlot(_data(x, y, yerr=e))
        ax = centered.draw(plot_type='hist')
        assert round(ax.containers[0][0].get_x(), 4) == -0.1282

    def test_invalid_plot_type_raises(self):
        x, y, _ = self._gauss()
        with pytest.raises(ValueError, match='scatter'):
            _make(x, y).draw(plot_type='scatter')

    def test_plot_type_accepts_the_enum_and_is_case_insensitive(self):
        x, y, _ = self._gauss()
        ax = _make(x, y).draw(plot_type=PdfPlotType.HIST)
        assert isinstance(ax.containers[0], BarContainer)
        ax = _make(x, y).draw(plot_type='HIST')
        assert isinstance(ax.containers[0], BarContainer)

    @pytest.mark.parametrize('mode, ylabel', [
        ('ratio', 'Fit / Data'),
        ('difference', 'Fit - Data'),
        ('diff', 'Fit - Data'),
        (HistComparisonMode.DIFFERENCE, 'Fit - Data'),
    ], ids=['ratio', 'difference', 'diff-alias', 'enum'])
    def test_the_comparison_mode_forms(self, mode, ylabel):
        """The comparison mode is a HistComparisonMode or its name, with
        'diff' accepted for 'difference'; the panel label follows it."""
        x = np.linspace(0, 10, 40)
        plot = PdfDistributionPlot({'A': {'x': x, 'y': x + 1}, 'B': {'x': x, 'y': 2 * x + 2}})
        _, ax_cmp = plot.draw(comparison_options={
            'components': {'reference': 'A', 'target': 'B'}, 'mode': mode})
        assert ax_cmp.get_ylabel() == ylabel

    def test_an_unknown_comparison_mode_raises(self):
        x = np.linspace(0, 10, 40)
        plot = PdfDistributionPlot({'A': {'x': x, 'y': x + 1}, 'B': {'x': x, 'y': 2 * x + 2}})
        with pytest.raises(ValueError, match='HistComparisonMode'):
            plot.draw(comparison_options={
                'components': {'reference': 'A', 'target': 'B'}, 'mode': 'residual'})

    def test_all_zero_comparison_raises_clearly(self):
        x = np.linspace(0, 10, 40)
        y = np.exp(-(x - 5) ** 2 / 2) + 0.5
        # an all-zero reference gives no finite ratio anywhere
        plot = PdfDistributionPlot({'A': {'x': x, 'y': np.zeros_like(x)},
                                    'B': {'x': x, 'y': y}})
        with pytest.raises(ValueError, match='no bins to compare'):
            plot.draw(comparison_options={'components': [{'reference': 'A', 'target': 'B'}]})


class TestDrawSurface:
    """The draw arguments that shape the frame, the annotation and the
    dataframe constructor."""

    def teardown_method(self):
        plt.close('all')

    @staticmethod
    def _plot():
        x = np.linspace(0, 10, 40)
        y = np.exp(-(x - 5) ** 2 / 2) + 0.5
        return PdfDistributionPlot(_data(x, y))

    def test_the_axis_arguments_reach_the_frame(self):
        """The labels, limits and scales given to draw reach the axes, and ypad
        lifts the upper limit only."""
        ax = self._plot().draw(xlabel='m', ylabel='Events', xmin=2, xmax=8,
                               ymin=1, ymax=200, logy=True)
        assert ax.get_xlabel() == 'm' and ax.get_ylabel() == 'Events'
        assert ax.get_xlim() == (2.0, 8.0) and ax.get_ylim() == (1.0, 200.0)
        assert ax.get_yscale() == 'log'
        plt.close('all')
        assert self._plot().draw(logx=True).get_xscale() == 'log'
        plt.close('all')
        default = self._plot().draw().get_ylim()
        plt.close('all')
        padded = self._plot().draw(ypad=0.5).get_ylim()
        assert padded[0] == default[0] and padded[1] > default[1]

    def test_set_annotation_writes_the_text_and_takes_its_styles(self):
        """The annotation lists the parameters then the statistics, formats
        values with val_fmt and takes keyword styles over the class entry."""
        plot = self._plot()
        plot.set_annotation(params={'mu': 1.5}, stats={'chi2': 2.0})
        ax = plot.draw()
        assert [text.get_text() for text in ax.texts] == ['mu = 1.50\n\nchi2 = 2.00\n']
        assert ax.texts[0].get_fontsize() == PdfDistributionPlot.STYLES['annotate']['fontsize']
        plt.close('all')
        plot = self._plot()
        plot.set_annotation(params={'mu': 1.5}, val_fmt='{:.3f}', fontsize=8)
        ax = plot.draw()
        assert ax.texts[0].get_text().startswith('mu = 1.500')
        assert ax.texts[0].get_fontsize() == 8

    def test_from_dataframes_builds_the_datasets(self):
        """from_dataframes bins the observable of each frame into a drawable
        dataset carrying the weighted entries."""
        rng = np.random.default_rng(0)
        frames = {'A': pd.DataFrame({'m': rng.normal(5, 1, 500),
                                     'w': np.full(500, 2.0)})}
        plot = PdfDistributionPlot.from_dataframes(frames, 'm', weight='w',
                                                   bin_range=(0, 10), nbins=10,
                                                   normalize=False)
        assert list(plot.data) == ['A']
        assert plot.data['A'].has_xerr and plot.data['A'].has_yerr
        assert plot.data['A'].y.sum() == 1000.0
        assert plot.draw() is not None

    def test_from_roofit_data_builds_the_datasets(self):
        """from_roofit_data bins the observable of a RooDataSet into a drawable
        dataset."""
        ROOT = pytest.importorskip('ROOT',
                                   reason='ROOT is not available in this environment')
        observable = ROOT.RooRealVar('m', 'm', 0, 10)
        observable.setBins(10)
        variables = ROOT.RooArgSet(observable)
        dataset = ROOT.RooDataSet('d', 'd', variables)
        for value in [0.5, 1.5, 1.6, 2.5, 5.5, 5.6, 8.5]:
            observable.setVal(value)
            dataset.add(variables)
        plot = PdfDistributionPlot.from_roofit_data(dataset, observable=observable)
        assert list(plot.data) == ['data']
        assert plot.data['data'].x == pytest.approx(np.arange(0.5, 10.0))
        assert plot.data['data'].y == pytest.approx([1, 2, 1, 0, 0, 2, 0, 0, 1, 0])
        assert plot.draw() is not None

    @pytest.mark.parametrize('err, expected', [
        ({'xerr': 0.2, 'yerr': 0.5}, (True, True)),
        ({'xerrlo': 0.1, 'xerrhi': 0.3}, (True, False)),
        ({'xerr': 0.1, 'xerrhi': 0.3},
         'invalid data: received both "xerr" and "xerrlo"/"xerrhi" attributes'),
    ], ids=['xerr-with-yerr', 'asymmetric-xerr', 'both-xerr-forms'])
    def test_the_x_error_forms(self, err, expected):
        """Symmetric and asymmetric x errors both draw; giving both forms of
        the same error is refused."""
        x = np.linspace(0, 10, 21)
        y = np.exp(-x / 3) * 100
        errors = {key: np.full_like(x, value) for key, value in err.items()}
        if isinstance(expected, str):
            with pytest.raises(ValueError, match=expected):
                _make(x, y, error_format='errorbar', **errors)
            return
        plot = _make(x, y, error_format='errorbar', **errors)
        ax = plot.draw()
        container = next(c for c in ax.containers if isinstance(c, ErrorbarContainer))
        assert (container.has_xerr, container.has_yerr) == expected


class TestBlindLabelResolution:
    """The masked part's label is the dataset-scoped 'masked' entry, or the
    class-wide 'masked' template filled with the dataset label."""

    def test_a_masked_draw_resolves_the_template_without_a_warning(self, capsys):
        x = np.linspace(0, 10, 21)
        plot = PdfDistributionPlot({'A': {'x': x, 'y': np.exp(-x / 3) * 100}})
        for plot_type in ('errorbar', 'hist'):
            plot.draw(mask_condition=[3, 6], plot_type=plot_type, show_error=False)
        assert 'Unresolved label placeholder' not in capsys.readouterr().out

    def test_the_masked_template_takes_the_dataset_label(self):
        x = np.linspace(0, 10, 21)
        plot = PdfDistributionPlot({'A': {'x': x, 'y': np.exp(-x / 3) * 100}},
                                   label_map={'A': 'Data', 'masked': '%(label)s [blind]'})
        ax = plot.draw(mask_condition=[3, 6], show_error=False)
        assert legend_texts(ax) == ['Data', 'Data [blind]']

    def test_a_scoped_blind_entry_labels_the_segment(self):
        x = np.linspace(0, 10, 21)
        y = np.exp(-x / 5)
        plot = PdfDistributionPlot(_data(x, y),
                                   label_map={'A.masked': 'A (masked)'})
        ax = plot.draw(mask_condition=[4.0, 6.0])
        labels = [line.get_label() for line in ax.lines]
        assert 'A (masked)' in labels


class TestLegendOrder:
    """A caller's legend_order applies verbatim; the default is the drawn
    datasets with blind entries as drawn."""

    @staticmethod
    def _two_dataset_plot():
        x = np.linspace(0, 10, 21)
        y = np.exp(-x / 5)
        return PdfDistributionPlot({'A': {'x': x, 'y': y},
                                    'B': {'x': x, 'y': 0.5 * y}})

    @pytest.mark.parametrize('legend_order, expected', [
        (['B', 'A'], ['B', 'A']),
        (['B'], ['B']),
        (None, ['A', 'B']),
    ], ids=['verbatim', 'pruned', 'default'])
    def test_the_legend_order(self, legend_order, expected):
        """The legend lists the requested entries in the requested order while
        every dataset stays drawn."""
        plot = self._two_dataset_plot()
        ax = plot.draw(legend_order=legend_order)
        assert legend_texts(ax) == expected
        assert len(ax.lines) >= 2


class TestDatasetSurface:
    """The uniform datasets= selection and its diagnostics."""

    def teardown_method(self):
        plt.close('all')

    @staticmethod
    def _two_dataset_plot(**kwargs):
        x = np.linspace(0, 10, 21)
        y = np.exp(-x / 5)
        return PdfDistributionPlot({'A': {'x': x, 'y': y},
                                    'B': {'x': x, 'y': 0.5 * y}}, **kwargs)

    def test_a_selection_draws_only_the_named_datasets(self):
        plot = self._two_dataset_plot()
        ax = plot.draw(datasets=['B'], plot_type='errorbar', show_error=False)
        legend = ax.get_legend()
        assert [t.get_text() for t in legend.get_texts()] == ['B']

    def test_an_unknown_dataset_name_raises_the_standard_diagnostic(self):
        plot = self._two_dataset_plot()
        with pytest.raises(
                ValueError,
                match=r"unknown dataset name\(s\): 'nope'; known: \['A', 'B'\]"):
            plot.draw(datasets=['nope'])

    @pytest.mark.parametrize('role', ['reference', 'target'])
    def test_an_unknown_comparison_name_raises_the_standard_diagnostic(self, role):
        plot = self._two_dataset_plot()
        options = {'components': [
            {'reference': 'A', 'target': 'B', role: 'nope'}]}
        with pytest.raises(
                ValueError,
                match=r"unknown dataset 'nope'; known: \['A', 'B'\]"):
            plot.draw(comparison_options=options)

    def test_an_extra_plot_options_key_is_latent_configuration(self):
        # an entry naming no loaded dataset is kept for a later load or
        # selection, like any other per-dataset map entry
        plot = self._two_dataset_plot(plot_options={'C': {'color': 'red'}})
        ax = plot.draw()
        assert ax.lines or ax.patches

    def test_a_reload_keeps_set_options_and_seeds_new_names(self):
        """A load keeps the error options of a name that carries them, applies
        those set for a name it brings in, and seeds any other name with the
        default format."""
        plot = self._two_dataset_plot()
        plot.set_error_options('A', display_format='fill', styles={'alpha': 0.5})
        plot.set_error_options('C', display_format='shade', styles={'alpha': 0.25})
        x = np.linspace(0, 10, 21)
        plot.load_data({'A': {'x': x, 'y': x}, 'C': {'x': x, 'y': x},
                        'D': {'x': x, 'y': x}})
        assert plot.error_options['A'] == {
            'display_format': ErrorDisplayFormat.FILL, 'styles': {'alpha': 0.5}}
        assert plot.error_options['C'] == {
            'display_format': ErrorDisplayFormat.SHADE, 'styles': {'alpha': 0.25}}
        assert plot.error_options['D'] == {
            'display_format': ErrorDisplayFormat.ERRORBAR, 'styles': None}


class TestDomainScopedStyles:
    """The draw artists resolve per-dataset styles and mapped colors through
    the framework: color_map, '<dataset>.<artist>' styles entries and
    styles_map scopes all reach them."""

    @staticmethod
    def _data():
        x = np.linspace(0, 10, 21)
        return {'A': {'x': x, 'y': np.exp(-x / 3) * 100,
                      'yerr': np.sqrt(np.exp(-x / 3) * 100)},
                'B': {'x': x, 'y': np.exp(-x / 5) * 80,
                      'yerr': np.sqrt(np.exp(-x / 5) * 80)}}

    def test_a_mapped_color_reaches_the_dataset_artists(self):
        plot = PdfDistributionPlot(self._data(), color_map={'A': 'red'})
        ax = plot.draw()
        assert to_hex('red') in {to_hex(line.get_color()) for line in ax.lines}

    def test_a_dataset_scoped_styles_entry_applies(self):
        plot = PdfDistributionPlot(self._data(),
                                   styles={'A.errorbar': {'marker': 's'}})
        ax = plot.draw()
        markers = {line.get_marker() for line in ax.lines}
        assert 's' in markers and 'o' in markers

    def test_a_dataset_scoped_blind_entry_applies(self):
        # the blind overlay draws on the error-free plot path
        x = np.linspace(0, 10, 21)
        data = {'A': {'x': x, 'y': np.exp(-x / 3) * 100}}
        plot = PdfDistributionPlot(
            data, styles={'A.masked.plot': {'linestyle': ':'}})
        ax = plot.draw(mask_condition=[3, 6])
        assert ':' in {line.get_linestyle() for line in ax.lines}

    def test_the_comparison_panel_scopes_to_its_target(self):
        plot = PdfDistributionPlot(
            self._data(),
            styles={'B.errorbar': {'marker': 'v'}})
        ax = plot.draw(comparison_options={'components': [{'reference': 'A', 'target': 'B'}]})
        ax_ratio = ax[1] if isinstance(ax, (tuple, list)) else None
        assert ax_ratio is not None
        assert 'v' in {line.get_marker() for line in ax_ratio.lines}


class TestComparisonEnvelope:

    def teardown_method(self):
        plt.close('all')

    def test_a_missing_components_key_is_refused(self):
        x = np.linspace(0, 10, 21)
        plot = PdfDistributionPlot(
            {'A': {'x': x, 'y': np.exp(-x / 3) * 100},
             'B': {'x': x, 'y': np.exp(-x / 5) * 80}})
        with pytest.raises(ValueError, match="'components'"):
            plot.draw(comparison_options={'reference': 'A', 'target': 'B'})

    def test_a_list_of_components_is_the_panel(self):
        """A bare list of components draws the panel the dict form draws."""
        x = np.linspace(0, 10, 21)

        def plot():
            return PdfDistributionPlot({'A': {'x': x, 'y': np.exp(-x / 3) * 100},
                                        'B': {'x': x, 'y': np.exp(-x / 5) * 80}})

        components = [{'reference': 'A', 'target': 'B'}]
        _, from_list = plot().draw(comparison_options=components)
        _, from_dict = plot().draw(comparison_options={'components': components})
        assert [np.asarray(line.get_ydata()).tolist() for line in from_list.lines] == \
               [np.asarray(line.get_ydata()).tolist() for line in from_dict.lines]

    def test_comparison_scoped_styles_reach_the_panel_ylabel(self):
        x = np.linspace(0, 10, 21)
        plot = PdfDistributionPlot(
            {'A': {'x': x, 'y': np.exp(-x / 3) * 100},
             'B': {'x': x, 'y': np.exp(-x / 5) * 80}},
            styles={'comparison.ylabel': {'fontsize': 23}})
        _, ax_ratio = plot.draw(comparison_options={
            'components': {'reference': 'A', 'target': 'B'}})
        assert ax_ratio.yaxis.label.get_size() == 23

    def test_panel_label_is_a_top_level_key(self):
        x = np.linspace(0, 10, 21)
        plot = PdfDistributionPlot(
            {'A': {'x': x, 'y': np.exp(-x / 3) * 100},
             'B': {'x': x, 'y': np.exp(-x / 5) * 80}})
        _, ax_ratio = plot.draw(comparison_options={
            'components': {'reference': 'A', 'target': 'B'},
            'ylabel': 'Data / MC'})
        assert ax_ratio.get_ylabel() == 'Data / MC'


class TestReferenceLineConfig:

    def teardown_method(self):
        plt.close('all')

    @staticmethod
    def _ratio_axis(**ctor_kw):
        x = np.linspace(0, 10, 21)
        plot = PdfDistributionPlot(
            {'A': {'x': x, 'y': np.exp(-x / 3) * 100},
             'B': {'x': x, 'y': np.exp(-x / 5) * 80}}, **ctor_kw)
        _, ax_ratio = plot.draw(
            comparison_options={'components': [{'reference': 'A', 'target': 'B'}]})
        return ax_ratio

    @staticmethod
    def _horizontal_lines(ax):
        return [line for line in ax.lines
                if len(set(np.asarray(line.get_ydata()))) == 1]

    @pytest.mark.parametrize('ctor_kwargs, drawn', [
        ({}, True),
        ({'config': {'draw_reference_line': False}}, False),
        ({'config_map': {'comparison': {'draw_reference_line': False}}}, False),
    ], ids=['default', 'config-off', 'comparison-scoped-off'])
    def test_the_reference_line(self, ctor_kwargs, drawn):
        """The comparison reference line renders unless a config entry, plain
        or comparison-scoped, turns it off."""
        lines = self._horizontal_lines(self._ratio_axis(**ctor_kwargs))
        assert bool(lines) is drawn


class TestCallableComparisonMode:
    """A callable comparison mode is Histogram1D.compare's: a function of the
    target and reference histograms returning the comparison histogram. The
    reference line sits where the mode maps the reference onto itself, when
    that is a constant."""

    @staticmethod
    def _panel(mode, **ctor_kw):
        x = np.linspace(0, 10, 21)
        plot = PdfDistributionPlot(
            {'A': {'x': x, 'y': np.exp(-x / 3) * 100 + 1},
             'B': {'x': x, 'y': np.exp(-x / 5) * 80 + 1}}, **ctor_kw)
        _, ax_cmp = plot.draw(comparison_options={
            'components': [{'reference': 'A', 'target': 'B'}], 'mode': mode})
        return plot, ax_cmp

    @staticmethod
    def _reference_lines(ax):
        return [line.get_ydata()[0] for line in ax.lines
                if len(set(np.asarray(line.get_ydata()))) == 1 and len(line.get_xdata()) == 2]

    def test_the_values_and_the_reference_line_of_a_relative_difference(self):
        plot, ax_cmp = self._panel(lambda t, r: (t - r) / r)
        a, b = plot.data['A'].y, plot.data['B'].y
        drawn = ax_cmp.containers[0].lines[0].get_ydata()
        assert drawn == pytest.approx((b - a) / a)
        assert self._reference_lines(ax_cmp) == [0.0]
        assert ax_cmp.get_ylabel() == ''

    def test_a_scaled_ratio_puts_the_reference_line_at_its_constant(self):
        _, ax_cmp = self._panel(lambda t, r: 100 * t / r)
        assert self._reference_lines(ax_cmp) == [100.0]

    def test_no_reference_line_when_the_mode_gives_no_constant(self):
        _, ax_cmp = self._panel(lambda t, r: t - 0.5 * r)
        assert self._reference_lines(ax_cmp) == []

    def test_the_errors_are_those_of_the_returned_histogram(self):
        x = np.linspace(0, 10, 21)
        data = {'A': {'x': x, 'y': x + 1, 'yerr': np.ones_like(x)},
                'B': {'x': x, 'y': 2 * x + 2, 'yerr': np.ones_like(x)}}
        component = {'components': [{'reference': 'A', 'target': 'B'}]}
        _, ax_cmp = PdfDistributionPlot(data).draw(
            comparison_options=dict(component, mode=lambda t, r: t / r))
        assert ax_cmp.containers[0].has_yerr
        without = lambda t, r: Histogram1D(bin_content=t.bin_content / r.bin_content,  # noqa: E731
                                           bin_edges=t.bin_edges, bin_errors=None)
        _, ax_cmp = PdfDistributionPlot(data).draw(
            comparison_options=dict(component, mode=without))
        assert not ax_cmp.containers[0].has_yerr

    def test_a_callable_must_return_a_histogram(self):
        with pytest.raises(TypeError, match='must return a Histogram1D'):
            self._panel(lambda t, r: t.bin_content / r.bin_content)

    def test_non_finite_values_are_left_out(self):
        def clipped(t, r):
            content = np.where(t.bin_content > 40, np.nan, t.bin_content / r.bin_content)
            return Histogram1D(bin_content=content, bin_edges=t.bin_edges, bin_errors=None)
        _, ax_cmp = self._panel(clipped)
        drawn = ax_cmp.containers[0].lines[0]
        assert np.all(np.isfinite(drawn.get_ydata())) and len(drawn.get_xdata()) < 21


class TestComparisonComponentOptions:
    """A comparison component carries its own plot/error options,
    defaulting from the target's; the reference contributes data only."""

    def teardown_method(self):
        plt.close('all')

    @staticmethod
    def _plot():
        x = np.linspace(0, 10, 21)
        return PdfDistributionPlot(
            {'A': {'x': x, 'y': np.exp(-x / 3) * 100,
                   'yerr': np.sqrt(np.exp(-x / 3) * 100)},
             'B': {'x': x, 'y': np.exp(-x / 5) * 80,
                   'yerr': np.sqrt(np.exp(-x / 5) * 80)}})

    @staticmethod
    def _fills(ax):
        return [c for c in ax.collections if isinstance(c, PolyCollection)]

    @staticmethod
    def _errorbar_lines(ax):
        container = next(c for c in ax.containers
                         if isinstance(c, ErrorbarContainer))
        return container.lines

    _TARGET_FILL = ('B', {'display_format': 'fill', 'styles': {'alpha': 0.35}})

    @pytest.mark.parametrize('error_options, component, expected', [
        (_TARGET_FILL, {}, {'fills': 1}),
        (('A', {'display_format': 'fill', 'styles': {'alpha': 0.35}}), {},
         {'fills': 0, 'caplines': 2, 'linewidth': 1}),
        (_TARGET_FILL, {'error_format': 'errorbar', 'error_styles': {'elinewidth': 4}},
         {'fills': 0, 'linewidth': 4}),
        (_TARGET_FILL, {'error_styles': {'color': 'gray'}},
         {'fills': 1, 'facecolor': ('gray', 0.35)}),
        (None, {'show_error': False},
         {'fills': 0, 'caplines': 0, 'linewidth': 0}),
        (('B', {'display_format': None}), {},
         {'fills': 0, 'caplines': 0, 'linewidth': 0}),
    ], ids=['target-drives', 'reference-ignored', 'component-format-override',
            'component-styles-merge', 'component-no-errors', 'target-format-none'])
    def test_the_component_error_options(self, error_options, component, expected):
        """The comparison takes its error decoration from the target's options,
        overridden by the component's own."""
        plot = self._plot()
        if error_options is not None:
            name, options = error_options
            plot.set_error_options(name, **options)
        _, ax_ratio = plot.draw(comparison_options={
            'components': [{'reference': 'A', 'target': 'B', **component}]})
        fills = self._fills(ax_ratio)
        assert len(fills) == expected['fills']
        if 'caplines' in expected:
            assert len(self._errorbar_lines(ax_ratio)[1]) == expected['caplines']
        if 'linewidth' in expected:
            barlinecols = self._errorbar_lines(ax_ratio)[2]
            assert np.atleast_1d(barlinecols[0].get_linewidth())[0] == expected['linewidth']
        if 'facecolor' in expected:
            color, alpha = expected['facecolor']
            facecolor = fills[0].get_facecolor()[0]
            assert np.allclose(facecolor[:3], to_rgb(color))
            assert facecolor[3] == pytest.approx(alpha)


class TestComparisonOptionsObject:
    """The panel is read through DistributionComparisonOptions: the object draws what
    the dict draws, and a malformed panel is refused before drawing."""

    def teardown_method(self):
        plt.close('all')

    @staticmethod
    def _plot(**kwargs):
        x = np.linspace(0, 10, 21)
        return PdfDistributionPlot(
            {'A': {'x': x, 'y': np.exp(-x / 3) * 100, 'yerr': np.sqrt(np.exp(-x / 3) * 100)},
             'B': {'x': x, 'y': np.exp(-x / 5) * 80, 'yerr': np.sqrt(np.exp(-x / 5) * 80)}},
            **kwargs)

    def test_the_options_object_draws_the_dict_panel(self):
        as_dict = {'components': {'reference': 'A', 'target': 'B', 'mode': 'difference'},
                   'ylabel': 'B - A'}
        _, from_dict = self._plot().draw(comparison_options=as_dict)
        _, from_object = self._plot().draw(comparison_options=DistributionComparisonOptions(
            components=[DistributionComparisonComponent(reference='A', target='B',
                                            mode=HistComparisonMode.DIFFERENCE)],
            ylabel='B - A'))
        assert from_object.get_ylabel() == from_dict.get_ylabel() == 'B - A'
        assert [np.asarray(line.get_ydata()).tolist() for line in from_object.lines] == \
               [np.asarray(line.get_ydata()).tolist() for line in from_dict.lines]

    def test_an_unknown_key_is_refused_before_drawing(self):
        plot = self._plot()
        with pytest.raises(ValueError, match=r"unknown comparison option\(s\) \['xlim'\]"):
            plot.draw(comparison_options={'components': {'reference': 'A', 'target': 'B'},
                                          'xlim': (0, 2)})
        assert plt.get_fignums() == []

    def test_a_histogram_component_is_refused(self):
        with pytest.raises(ValueError, match="plot_format must be 'errorbar', got 'hist'"):
            self._plot().draw(comparison_options={
                'components': {'reference': 'A', 'target': 'B'}, 'plot_format': 'hist'})

    def test_the_panel_range_and_padding(self):
        _, centred = self._plot().draw(comparison_options=[{'reference': 'A', 'target': 'B'}])
        _, padded = self._plot().draw(comparison_options={
            'components': [{'reference': 'A', 'target': 'B'}], 'ypad': 0.5})
        _, fixed = self._plot().draw(comparison_options={
            'components': [{'reference': 'A', 'target': 'B'}], 'ylim': (0.5, 1.5)})
        assert fixed.get_ylim() == (0.5, 1.5)
        low, high = centred.get_ylim()
        padded_low, padded_high = padded.get_ylim()
        assert padded_low < low < 1 < high < padded_high

    def test_the_panel_error_format_is_the_component_default(self):
        plot = self._plot()
        plot.set_error_options('B', display_format='errorbar')
        _, ax_ratio = plot.draw(comparison_options={
            'components': [{'reference': 'A', 'target': 'B'}], 'error_format': 'fill'})
        assert len([c for c in ax_ratio.collections if isinstance(c, PolyCollection)]) == 1
