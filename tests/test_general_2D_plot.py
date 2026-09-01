"""Tests for General2DPlot's resolution surfaces and draw options."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import LogNorm, Normalize, to_rgb

from quickstats.plots import General2DPlot


_XG, _YG = np.meshgrid(np.linspace(0.0, 4.0, 9), np.linspace(0.0, 4.0, 9))


def _frame(scale=1.0):
    return pd.DataFrame({
        'x': _XG.ravel(),
        'y': _YG.ravel(),
        'z': scale * (1.0 + _XG.ravel() + 0.5 * _YG.ravel()),
    })


@pytest.fixture
def data():
    return {'A': _frame(1.0), 'B': _frame(1.5)}


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def _scatter_facecolor(ax):
    return tuple(np.round(ax.collections[0].get_facecolor()[0][:3], 4))


class TestConstructorSurface:

    def test_standard_options_accepted(self, data):
        plot = General2DPlot(
            data, color_map={'A': 'red'}, label_map={'A': 'A'},
            color_cycle_map={},
            figure_index=None, verbosity='WARNING')
        assert plot.draw('x', 'y', 'z') is not None

    def test_template_option_merges_beneath_explicit_options(self, data):
        plot = General2DPlot(
            data, label_map={'A': 'Explicit'},
            template={'label_map': {'A': 'Templated', 'B': 'Templated'}})
        assert plot.label_map['A'] == 'Explicit'
        assert plot.label_map['B'] == 'Templated'


class TestResolution:

    def test_color_map_colors_the_scatter(self, data):
        plot = General2DPlot(data, color_map={'A': 'red'})
        ax = plot.draw('x', 'y', 'z', datasets=['A'], elements='scatter',
                       draw_colorbar=False)
        assert _scatter_facecolor(ax) == tuple(np.round(to_rgb('red'), 4))

    def test_label_map_labels_the_legend(self, data):
        plot = General2DPlot(data, label_map={'A': 'Dataset A'})
        ax = plot.draw('x', 'y', 'z', datasets=['A'], elements='scatter',
                       draw_colorbar=False)
        assert 'Dataset A' in [t.get_text() for t in ax.get_legend().get_texts()]

    def test_wildcard_styles_map_reaches_the_scatter(self):
        plot = General2DPlot({'A': _frame()},
                             styles_map={'*': {'scatter': {'c': 'green'}}})
        ax = plot.draw('x', 'y', 'z', elements='scatter',
                       draw_colorbar=False)
        assert _scatter_facecolor(ax) == tuple(np.round(to_rgb('green'), 4))

    def test_color_map_does_not_leak_into_the_colormesh(self, data):
        # a color_map entry must not inject a scalar color into pcolormesh
        plot = General2DPlot(data, color_map={'A': 'red'})
        ax = plot.draw('x', 'y', 'z', datasets=['A'])  # must not raise
        assert ax.collections


class TestDrawArguments:

    def test_explicit_contour_levels_win_over_styles(self):
        plot = General2DPlot(_frame(), styles={'contour': {'levels': [1.0, 2.0]}})
        plot.draw('x', 'y', 'z', elements='contour',
                  contour_levels=[2.0, 4.0, 6.0], draw_colorbar=False)
        assert list(plot.get_handle('contour').levels) == [2.0, 4.0, 6.0]

    def test_logz_alone_gives_a_log_colorbar(self):
        plot = General2DPlot(_frame())
        ax = plot.draw('x', 'y', 'z', logz=True)
        assert isinstance(ax.collections[0].norm, LogNorm)

    def test_zmin_zmax_set_the_norm(self):
        plot = General2DPlot(_frame())
        ax = plot.draw('x', 'y', 'z', zmin=1.0, zmax=5.0)
        norm = ax.collections[0].norm
        assert isinstance(norm, Normalize) and (norm.vmin, norm.vmax) == (1.0, 5.0)

    def test_lone_zmin_raises(self):
        with pytest.raises(ValueError, match='zmin and zmax'):
            General2DPlot(_frame()).draw('x', 'y', 'z', zmin=1.5)

    def test_norm_with_zmin_raises(self):
        with pytest.raises(ValueError, match='both'):
            General2DPlot(_frame()).draw('x', 'y', 'z', zmin=1.0, zmax=5.0,
                                         norm=Normalize(0, 1))


class TestColormapResolution:
    """Each field carries its own colormap; color_cycle_map replaces it by
    artist, by dataset, or by both."""

    def _cmap(self, plot, name, artist):
        value = plot.resolve_target_styles([name])[name][artist]['cmap']
        return getattr(value, 'name', value)

    def test_each_field_carries_its_own(self, data):
        plot = General2DPlot(data)
        assert self._cmap(plot, 'A', 'pcolormesh') == 'plasma'
        assert self._cmap(plot, 'A', 'contour') == 'GnBu'

    def test_an_artist_key_maps_every_dataset(self, data):
        plot = General2DPlot(data, color_cycle_map={'contour': 'magma'})
        assert self._cmap(plot, 'A', 'contour') == 'magma'
        assert self._cmap(plot, 'B', 'contour') == 'magma'
        assert self._cmap(plot, 'A', 'pcolormesh') == 'plasma'

    def test_a_dataset_key_maps_its_fields(self, data):
        plot = General2DPlot(data, color_cycle_map={'A': 'viridis'})
        assert self._cmap(plot, 'A', 'pcolormesh') == 'viridis'
        assert self._cmap(plot, 'A', 'contour') == 'viridis'
        assert self._cmap(plot, 'B', 'pcolormesh') == 'plasma'

    def test_the_more_specific_key_wins(self, data):
        plot = General2DPlot(data, color_cycle_map={'A.*': 'viridis',
                                                    'A.contour': 'cividis'})
        assert self._cmap(plot, 'A', 'contour') == 'cividis'
        assert self._cmap(plot, 'A', 'pcolormesh') == 'viridis'

    def test_the_draw_argument_wins_over_a_mapping(self, data):
        plot = General2DPlot(data, color_cycle_map={'A': 'viridis'})
        styles = plot.resolve_target_styles(['A'], cmap='inferno')
        assert styles['A']['pcolormesh']['cmap'] == 'inferno'


class TestContourLabels:

    def test_clabel_loc_places_the_labels(self):
        plot = General2DPlot(_frame())
        ax = plot.draw('x', 'y', 'z', elements='contour',
                       draw_clabel=True, clabel_loc=[(1.0, 1.0), (3.0, 3.0)])
        assert len(ax.texts) == 2

    def test_the_format_is_a_styles_entry(self):
        plot = General2DPlot(_frame(), styles={'clabel': {'fmt': '%1.1f'}})
        ax = plot.draw('x', 'y', 'z', elements='contour',
                       draw_clabel=True)
        assert all(text.get_text().count('.') == 1
                   and len(text.get_text().split('.')[1]) == 1
                   for text in ax.texts)


class TestGlobalNorm:

    def test_an_unknown_dataset_raises(self, data):
        with pytest.raises(ValueError, match="unknown dataset name.*'nope'"):
            General2DPlot(data).get_global_norm('z', ['A', 'nope'])

    def test_a_missing_column_raises(self, data):
        with pytest.raises(ValueError, match='No column "nope"'):
            General2DPlot(data).get_global_norm('nope', ['A'])

    def test_an_empty_selection_raises(self, data):
        with pytest.raises(ValueError, match='at least one dataset'):
            General2DPlot(data).get_global_norm('z', [])

    def test_no_selection_spans_every_dataset(self, data):
        norm = General2DPlot(data).get_global_norm('z')
        both = np.concatenate([data['A']['z'].values, data['B']['z'].values])
        assert (norm.vmin, norm.vmax) == (both.min(), both.max())

    def test_the_range_spans_the_selected_datasets(self, data):
        norm = General2DPlot(data).get_global_norm('z', ['A', 'B'])
        both = np.concatenate([data['A']['z'].values, data['B']['z'].values])
        assert (norm.vmin, norm.vmax) == (both.min(), both.max())


class TestValidation:

    def test_bad_colorbar_target_raises(self, data):
        with pytest.raises(ValueError, match='colorbar target'):
            General2DPlot(data).draw('x', 'y', 'z', colorbar_targets=['Aa'])

    def test_collinear_data_raises_clearly(self):
        df = pd.DataFrame({'x': [1., 2., 3.], 'y': [1., 1., 1.], 'z': [1., 2., 3.]})
        with pytest.raises(ValueError, match='collinear'):
            General2DPlot(df).draw('x', 'y', 'z')


class TestLegendRegistry:

    def test_colorbar_is_not_a_legend_handle(self):
        plot = General2DPlot(_frame())
        plot.draw('x', 'y', 'z')
        assert plot.get_handle('cbar') is None

    def test_class_state_not_mutated(self, data):
        import copy
        before = copy.deepcopy(General2DPlot.STYLES)
        plot = General2DPlot(data, styles={'scatter': {'s': 99}})
        plot.draw('x', 'y', 'z', elements=('colormesh', 'scatter'))
        plot.draw('x', 'y', 'z', elements=('colormesh', 'scatter'))
        assert General2DPlot.STYLES == before


class TestElementsSelection:
    """draw selects the per-dataset elements through one option: a name or
    a sequence applies to every dataset, a dictionary selects per dataset
    with omitted datasets keeping the default."""

    def test_the_default_is_the_colormesh(self, data):
        plot = General2DPlot(data)
        ax = plot.draw('x', 'y', 'z', datasets=['A'])
        assert any(c.get_array() is not None for c in ax.collections)

    def test_a_dict_selects_per_dataset(self, data):
        plot = General2DPlot(data)
        ax = plot.draw('x', 'y', 'z', datasets=['A', 'B'],
                       elements={'A': ('scatter',), 'B': ('contour',)},
                       draw_colorbar=False)
        # A: one scatter collection; B: contour lines, no second scatter
        from matplotlib.collections import PathCollection
        from matplotlib.contour import ContourSet
        scatters = [c for c in ax.collections
                    if isinstance(c, PathCollection)
                    and not isinstance(c, ContourSet)]
        contours = [c for c in ax.collections if isinstance(c, ContourSet)]
        assert len(scatters) == 1
        assert len(contours) == 1

    def test_an_unknown_element_is_refused(self, data):
        plot = General2DPlot(data)
        with pytest.raises(ValueError, match='unknown element'):
            plot.draw('x', 'y', 'z', datasets=['A'], elements='bestfit')

    def test_a_selection_naming_an_undrawn_dataset_is_refused(self, data):
        plot = General2DPlot(data)
        with pytest.raises(ValueError, match='not being drawn'):
            plot.draw('x', 'y', 'z', datasets=['A'],
                      elements={'B': ('scatter',)})


class TestColorbarStrips:
    """Colorbars occupy margin strips: the plot keeps its size, no axes
    locator is installed, labels are fitted like any axes', and stacked
    strips clear one another's labels."""

    LONG_MATH = (r'Reconstructed invariant mass $m_{\gamma\gamma jj}$ '
                 r'of the selected candidates [GeV]')

    @staticmethod
    def _inches(ax):
        width, height = ax.figure.get_size_inches()
        box = ax.get_position()
        return (box.x0 * width, box.y0 * height,
                box.width * width, box.height * height)

    def test_no_locator_and_the_long_label_fits(self, data):
        plot = General2DPlot(data)
        ax = plot.draw('x', 'y', 'z', ylabel=self.LONG_MATH,
                       draw_colorbar=True)
        assert ax.get_axes_locator() is None
        figure = ax.figure
        figure.canvas.draw()
        box = ax.yaxis.label.get_window_extent(
            figure.canvas.get_renderer())
        assert box.y0 >= 0

    def test_the_plot_keeps_its_size(self, data):
        bare = General2DPlot(data).draw('x', 'y', 'z',
                                        draw_colorbar=False)
        with_bars = General2DPlot(data).draw('x', 'y', 'z',
                                             draw_colorbar=True)
        assert self._inches(with_bars) == pytest.approx(
            self._inches(bare), abs=1e-9)

    def test_stacked_strips_clear_the_previous_labels(self, data):
        plot = General2DPlot(data)
        ax = plot.draw('x', 'y', 'z', draw_colorbar=True)
        assert len(plot.caxs) == 2
        figure = ax.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        first, second = plot.caxs
        first_right = max(
            artist.get_window_extent(renderer).x1
            for artist in [first, *first.get_yticklabels()]
        )
        assert second.get_window_extent(renderer).x0 >= first_right - 1e-6

    def test_a_colorbar_free_draw_fits_the_labels(self, data):
        plot = General2DPlot(data)
        ax = plot.draw('x', 'y', 'z', ylabel=self.LONG_MATH,
                       draw_colorbar=False)
        figure = ax.figure
        figure.canvas.draw()
        box = ax.yaxis.label.get_window_extent(
            figure.canvas.get_renderer())
        assert box.y0 >= 0
