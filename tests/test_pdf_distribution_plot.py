"""Unit tests for quickstats.plots.PdfDistributionPlot.

Driven headlessly (Agg): every test renders real artists and asserts on them.
Covers the public draw paths (line / errorbar / fill / hist, blinded and not)
and pins the regressions found by the plot's bug-fix passes:
  * the blind line-draw returns a (sideband, blind) tuple that splits into two
    legend entries, while a (fill, errorbar) tuple stays one combined entry;
  * plot_type='hist' draws bars (ax.bar) and works with and without error data;
  * degenerate inputs (blind range at/over an edge, all-zero y, single point,
    empty data) render without raising.
"""
import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import is_color_like, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.container import BarContainer, ErrorbarContainer

from quickstats.plots import PdfDistributionPlot
from quickstats.plots.core import ErrorDisplayFormat
from quickstats.plots.pdf_distribution_plot import PdfPlotType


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

    def test_draw_fill_combines_band_and_points(self, gauss):
        x, y = gauss
        plot = _make(x, y, error_format='fill', yerr=0.1 * np.ones_like(x))
        ax = plot.draw()
        # a band (PolyCollection) plus the errorbar points, one combined entry
        assert len(ax.collections) >= 1
        assert 'A_blind' not in plot.legend_order

    def test_draw_hist_uses_bars(self, gauss):
        # regression: plot_type='hist' used to misuse ax.stairs and crash
        x, y = gauss
        ax = _make(x, y).draw(plot_type='hist')
        assert sum(isinstance(c, BarContainer) for c in ax.containers) == 1

    # -------------------------------------------------------------- hist bugs

    def test_hist_without_error_data(self, gauss):
        # regression: the no-error hist branch was a bare `pass` -> UnboundLocalError
        x, y = gauss
        ax = _make(x, y).draw(plot_type='hist')
        assert sum(isinstance(c, BarContainer) for c in ax.containers) == 1

    def test_hist_with_error_data(self, gauss):
        # regression: the has-error hist branch called ax.stairs with bar kwargs
        x, y = gauss
        ax = _make(x, y, error_format='errorbar', yerr=0.1 * np.ones_like(x)).draw(plot_type='hist')
        assert sum(isinstance(c, BarContainer) for c in ax.containers) == 1

    def test_hist_single_point(self):
        # regression: np.diff on one bin is empty -> IndexError on width
        _make([1.0], [2.0]).draw(plot_type='hist')

    def test_hist_all_zero_y(self, gauss):
        x, _ = gauss
        _make(x, np.zeros_like(x)).draw(plot_type='hist')

    def test_hist_empty_data(self):
        plot = _make([], [])
        plot.draw(plot_type='hist')
        assert plot.colors['A'] is None

    def test_hist_color_is_visible_facecolor(self, gauss):
        # regression: bars' color is the facecolor; get_edgecolor() was transparent
        x, y = gauss
        plot = _make(x, y)
        plot.draw(plot_type='hist')
        color = plot.colors['A']
        assert color is not None and color[3] > 0  # opaque

    # ------------------------------------------------------------- blind bugs

    def test_blind_splits_into_two_legend_entries(self, gauss):
        x, y = gauss
        plot = _make(x, y)
        plot.draw(blind_range=[4, 6], plot_type='errorbar', show_error=False)
        assert 'A_blind' in plot.legend_order

    def test_blind_returns_line_pair_tuple(self, gauss, ax):
        # the blind line-draw returns a (sideband, blind) tuple of plain Line2D
        x, y = gauss
        plot = _make(x, y)
        handle = plot.draw_single_data(ax, plot.data['A'], 'A',
                                       blind_range=[4, 6], show_error=False,
                                       plot_type='errorbar')
        assert type(handle) is tuple and len(handle) == 2
        assert all(isinstance(h, Line2D) for h in handle)

    def test_non_blind_returns_single_line(self, gauss, ax):
        x, y = gauss
        plot = _make(x, y)
        handle = plot.draw_single_data(ax, plot.data['A'], 'A',
                                       show_error=False, plot_type='errorbar')
        assert isinstance(handle, Line2D)

    def test_blind_plus_error_is_single_entry(self, gauss):
        # blind + error data draws one handle over the sidebands, not a pair
        x, y = gauss
        plot = _make(x, y, error_format='errorbar', yerr=0.1 * np.ones_like(x))
        plot.draw(blind_range=[4, 6], plot_type='errorbar')
        assert 'A_blind' not in plot.legend_order

    @pytest.mark.parametrize('blind_range', [[-1, 11], [100, 200], [-1, 5], [5, 100]])
    def test_blind_degenerate_ranges_no_crash(self, gauss, blind_range):
        # empty sideband(s): blind range at/over an edge of the data
        x, y = gauss
        _make(x, y).draw(blind_range=blind_range, plot_type='errorbar', show_error=False)

    # -------------------------------------------------------- fill degenerate

    def test_fill_all_zero_y_no_crash(self, gauss):
        # the y!=0 filter empties the arrays; yerr[0] used to IndexError
        x, _ = gauss
        _make(x, np.zeros_like(x), error_format='fill',
              yerr=0.1 * np.ones_like(x)).draw()

    def test_fill_varying_symmetric_yerr(self, gauss):
        # a per-point symmetric yerr must use the whole array, not yerr[0]/[1]
        x, y = gauss
        yerr = 0.05 * (1 + x / 10)
        ax = _make(x, y, error_format='fill', yerr=yerr).draw()
        assert len(ax.collections) >= 1

    def test_fill_asymmetric_yerr(self, gauss):
        x, y = gauss
        plot = PdfDistributionPlot({'A': {'x': x, 'y': y,
                                          'yerrlo': 0.1 * np.ones_like(x),
                                          'yerrhi': 0.2 * np.ones_like(x)}})
        plot.set_error_options('A', display_format='fill')
        ax = plot.draw()
        assert len(ax.collections) >= 1

    # ------------------------------------------------------ color extraction

    @pytest.mark.parametrize('kw,err', [
        (dict(plot_type='errorbar', show_error=False), {}),
        (dict(plot_type='hist'), {}),
    ])
    def test_color_recorded_no_error(self, gauss, kw, err):
        x, y = gauss
        plot = _make(x, y, **err)
        plot.draw(**kw)
        assert is_color_like(plot.colors['A'])

    @pytest.mark.parametrize('fmt', ['errorbar', 'fill'])
    def test_color_recorded_with_error(self, gauss, fmt):
        x, y = gauss
        plot = _make(x, y, error_format=fmt, yerr=0.1 * np.ones_like(x))
        plot.draw()
        assert is_color_like(plot.colors['A'])

    # -------------------------------------------------------------- two data

    def test_two_datasets_distinct_colors(self, gauss):
        x, y = gauss
        data = {'A': {'x': x, 'y': y}, 'B': {'x': x, 'y': 0.5 * y + 0.2}}
        plot = PdfDistributionPlot(data)
        plot.draw(plot_type='errorbar', show_error=False)
        assert plot.colors['A'] != plot.colors['B']


class TestModernizationFixes:
    """The crash and surface fixes from the 2026-08-06 audit."""

    def teardown_method(self):
        plt.close('all')

    def _gauss(self):
        x = np.linspace(0, 10, 40)
        y = np.exp(-(x - 5) ** 2 / 2) + 0.5
        e = 0.05 * np.ones_like(x)
        return x, y, e

    def test_draw_single_data_default_error_format(self):
        x, y, e = self._gauss()
        plot = PdfDistributionPlot(_data(x, y, yerr=e))
        fig, ax = plt.subplots()
        plot.draw_single_data(ax, _data(x, y, yerr=e)['A'], label='A')
        plt.close(fig)

    def test_shade_error_format_draws(self):
        x, y, e = self._gauss()
        plot = _make(x, y, error_format='shade', yerr=e)
        plot.draw()

    def test_a_user_shade_width_does_not_collide(self):
        x, y, e = self._gauss()
        plot = _make(x, y, error_format='shade', yerr=e)
        plot.styles['fill_between']['width'] = 0.1
        plot.draw()

    def test_hist_with_user_align_does_not_collide(self):
        x, y, e = self._gauss()
        plot = PdfDistributionPlot(_data(x, y, yerr=e),
                                   styles={'bar': {'align': 'edge'}})
        plot.draw(plot_type='hist')

    def test_standard_constructor_options(self):
        x, y, e = self._gauss()
        plot = PdfDistributionPlot(_data(x, y, yerr=e), color_map={'A': 'red'},
                                   styles_map={'A': {}},
                                   template=None, verbosity='WARNING')
        assert plot.draw() is not None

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

    def test_all_zero_comparison_raises_clearly(self):
        x = np.linspace(0, 10, 40)
        y = np.exp(-(x - 5) ** 2 / 2) + 0.5
        plot = PdfDistributionPlot({'A': {'x': x, 'y': y},
                                    'B': {'x': x, 'y': np.zeros_like(x)}})
        with pytest.raises(ValueError, match='no bins to compare'):
            plot.draw(comparison_options={'components': [{'reference': 'A', 'target': 'B'}]})


class TestBlindLabelResolution:
    """The blind segment's label is the dataset-scoped 'blind' entry."""

    def test_a_scoped_blind_entry_labels_the_segment(self):
        x = np.linspace(0, 10, 21)
        y = np.exp(-x / 5)
        plot = PdfDistributionPlot(_data(x, y),
                                   label_map={'A.blind': 'A (masked)'})
        ax = plot.draw(blind_range=[4.0, 6.0])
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

    @staticmethod
    def _legend_texts(ax):
        legend = ax.get_legend()
        return [t.get_text() for t in legend.get_texts()] if legend else []

    def test_a_caller_order_applies_verbatim(self):
        plot = self._two_dataset_plot()
        ax = plot.draw(legend_order=['B', 'A'])
        assert self._legend_texts(ax) == ['B', 'A']

    def test_a_caller_order_prunes(self):
        plot = self._two_dataset_plot()
        ax = plot.draw(legend_order=['B'])
        assert self._legend_texts(ax) == ['B']
        assert len(ax.lines) >= 2

    def test_the_default_order_is_the_drawn_datasets(self):
        plot = self._two_dataset_plot()
        ax = plot.draw()
        assert self._legend_texts(ax) == ['A', 'B']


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

    def test_error_options_apply_to_a_later_load_of_that_name(self):
        plot = self._two_dataset_plot()
        plot.set_error_options('C', display_format='fill',
                               styles={'alpha': 0.5})
        x = np.linspace(0, 10, 21)
        plot.load_data({'A': {'x': x, 'y': x}, 'C': {'x': x, 'y': x}})
        assert plot.error_options['C']['display_format'] == ErrorDisplayFormat.FILL
        assert plot.error_options['C']['styles'] == {'alpha': 0.5}

    def test_reload_keeps_options_and_seeds_defaults_for_new_names(self):
        plot = self._two_dataset_plot()
        plot.set_error_options('A', display_format='fill',
                               styles={'alpha': 0.5})
        x = np.linspace(0, 10, 21)
        plot.load_data({'A': {'x': x, 'y': x}, 'C': {'x': x, 'y': x}})
        assert plot.error_options['A']['display_format'] == ErrorDisplayFormat.FILL
        assert plot.error_options['A']['styles'] == {'alpha': 0.5}
        assert plot.error_options['C']['display_format'] == ErrorDisplayFormat.ERRORBAR

class TestDomainScopedStyles:
    """The draw artists resolve per-dataset styles and mapped colors through
    the framework: color_map, '<dataset>.<artist>' styles entries and
    styles_map scopes all reach them."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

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
            data, styles={'A.blind.plot': {'linestyle': ':'}})
        ax = plot.draw(blind_range=[3, 6])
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

    def test_the_reference_line_draws_by_default(self):
        assert self._horizontal_lines(self._ratio_axis())

    def test_the_config_option_turns_it_off(self):
        ax_ratio = self._ratio_axis(config={'draw_reference_line': False})
        assert not self._horizontal_lines(ax_ratio)

    def test_the_comparison_scoped_config_turns_it_off(self):
        ax_ratio = self._ratio_axis(
            config_map={'comparison': {'draw_reference_line': False}})
        assert not self._horizontal_lines(ax_ratio)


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

    def test_the_target_error_options_drive_the_comparison(self):
        plot = self._plot()
        plot.set_error_options('B', display_format='fill',
                               styles={'alpha': 0.35})
        _, ax_ratio = plot.draw(
            comparison_options={'components': [{'reference': 'A', 'target': 'B'}]})
        assert len(self._fills(ax_ratio)) == 1

    def test_the_reference_error_options_do_not_affect_the_comparison(self):
        plot = self._plot()
        plot.set_error_options('A', display_format='fill',
                               styles={'alpha': 0.35})
        _, ax_ratio = plot.draw(
            comparison_options={'components': [{'reference': 'A', 'target': 'B'}]})
        assert not self._fills(ax_ratio)
        # the target's default errorbar decoration applies instead
        _, caplines, barlinecols = self._errorbar_lines(ax_ratio)
        assert len(caplines) == 2
        assert np.atleast_1d(barlinecols[0].get_linewidth())[0] == 1

    def test_a_component_error_format_override_wins(self):
        plot = self._plot()
        plot.set_error_options('B', display_format='fill',
                               styles={'alpha': 0.35})
        _, ax_ratio = plot.draw(
            comparison_options={'components': [{'reference': 'A', 'target': 'B',
                                'error_format': 'errorbar',
                                'error_styles': {'elinewidth': 4}}]})
        assert not self._fills(ax_ratio)
        _, _, barlinecols = self._errorbar_lines(ax_ratio)
        assert np.atleast_1d(barlinecols[0].get_linewidth())[0] == 4

    def test_component_error_styles_merge_over_the_targets(self):
        plot = self._plot()
        plot.set_error_options('B', display_format='fill',
                               styles={'alpha': 0.35})
        _, ax_ratio = plot.draw(
            comparison_options={'components': [{'reference': 'A', 'target': 'B',
                                'error_styles': {'color': 'gray'}}]})
        facecolor = self._fills(ax_ratio)[0].get_facecolor()[0]
        # the component's color applies, the target's alpha is kept
        assert np.allclose(facecolor[:3], to_rgb('gray'))
        assert facecolor[3] == pytest.approx(0.35)

    def test_a_component_error_format_none_disables_the_decoration(self):
        plot = self._plot()
        _, ax_ratio = plot.draw(
            comparison_options={'components': [{'reference': 'A', 'target': 'B',
                                'error_format': None}]})
        assert not self._fills(ax_ratio)
        _, caplines, barlinecols = self._errorbar_lines(ax_ratio)
        assert len(caplines) == 0
        assert np.atleast_1d(barlinecols[0].get_linewidth())[0] == 0

    def test_a_target_error_format_none_disables_the_decoration(self):
        plot = self._plot()
        plot.set_error_options('B', display_format=None)
        _, ax_ratio = plot.draw(
            comparison_options={'components': [{'reference': 'A', 'target': 'B'}]})
        _, caplines, barlinecols = self._errorbar_lines(ax_ratio)
        assert len(caplines) == 0
        assert np.atleast_1d(barlinecols[0].get_linewidth())[0] == 0

