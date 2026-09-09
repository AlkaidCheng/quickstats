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


def _scatter_facecolor(ax):
    return tuple(np.round(ax.collections[0].get_facecolor()[0][:3], 4))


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

    @pytest.mark.parametrize('kwargs, match', [
        pytest.param({'zmin': 1.5}, 'zmin and zmax', id='lone-zmin'),
        pytest.param({'zmin': 1.0, 'zmax': 5.0, 'norm': Normalize(0, 1)},
                     'both', id='norm-with-zmin-zmax'),
    ])
    def test_an_impossible_z_range_raises(self, kwargs, match):
        """The z-range arguments are refused unless zmin and zmax come as a
        pair and no explicit norm is given."""
        with pytest.raises(ValueError, match=match):
            General2DPlot(_frame()).draw('x', 'y', 'z', **kwargs)

    def test_logz_takes_the_explicit_z_range(self):
        """logz builds a LogNorm over the given zmin and zmax."""
        ax = General2DPlot(_frame()).draw('x', 'y', 'z', logz=True,
                                          zmin=1.0, zmax=5.0)
        norm = ax.collections[0].norm
        assert isinstance(norm, LogNorm)
        assert (norm.vmin, norm.vmax) == (1.0, 5.0)

    def test_log_scales_apply_to_both_axes(self):
        """logx and logy set the scale of their own axis."""
        ax = General2DPlot(_frame()).draw('x', 'y', 'z', logx=True, logy=True)
        assert (ax.get_xscale(), ax.get_yscale()) == ('log', 'log')

    def test_the_transform_applies_before_the_normalization(self):
        """The transform reaches the field the normalization is taken over."""
        plain = General2DPlot(_frame()).draw('x', 'y', 'z')
        doubled = General2DPlot(_frame()).draw('x', 'y', 'z',
                                               transform=lambda z: 2.0 * z)
        assert (plain.collections[0].norm.vmin,
                plain.collections[0].norm.vmax) == (1.0, 7.0)
        assert (doubled.collections[0].norm.vmin,
                doubled.collections[0].norm.vmax) == (2.0, 14.0)


class TestColormapResolution:
    """Each field carries its own colormap; color_cycle_map replaces it by
    artist, by dataset, or by both."""

    @staticmethod
    def _cmap(plot, name, artist, cmap=None):
        value = plot.resolve_target_styles([name], cmap=cmap)[name][artist]['cmap']
        return getattr(value, 'name', value)

    @pytest.mark.parametrize('mapping, cmap, expected', [
        pytest.param({}, None,
                     [('A', 'pcolormesh', 'plasma'), ('A', 'contour', 'GnBu')],
                     id='each-field-its-own'),
        pytest.param({'contour': 'magma'}, None,
                     [('A', 'contour', 'magma'), ('B', 'contour', 'magma'),
                      ('A', 'pcolormesh', 'plasma')],
                     id='an-artist-key-maps-every-dataset'),
        pytest.param({'A': 'viridis'}, None,
                     [('A', 'pcolormesh', 'viridis'), ('A', 'contour', 'viridis'),
                      ('B', 'pcolormesh', 'plasma')],
                     id='a-dataset-key-maps-its-fields'),
        pytest.param({'A.*': 'viridis', 'A.contour': 'cividis'}, None,
                     [('A', 'contour', 'cividis'), ('A', 'pcolormesh', 'viridis')],
                     id='the-more-specific-key-wins'),
        pytest.param({'A': 'viridis'}, 'inferno',
                     [('A', 'pcolormesh', 'inferno')],
                     id='the-draw-argument-wins'),
    ])
    def test_the_colormap_of_each_field(self, data, mapping, cmap, expected):
        plot = General2DPlot(data, color_cycle_map=mapping)
        assert [self._cmap(plot, name, artist, cmap)
                for name, artist, _ in expected] == [c for *_, c in expected]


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

    @pytest.mark.parametrize('args, match', [
        pytest.param(('z', ['A', 'nope']), "unknown dataset name.*'nope'",
                     id='unknown-dataset'),
        pytest.param(('nope', ['A']), 'No column "nope"', id='missing-column'),
        pytest.param(('z', []), 'at least one dataset', id='empty-selection'),
    ])
    def test_a_bad_span_raises(self, data, args, match):
        """A span that names an unknown dataset, a missing column or no
        dataset at all is refused."""
        with pytest.raises(ValueError, match=match):
            General2DPlot(data).get_global_norm(*args)

    @pytest.mark.parametrize('datasets', [None, ['A', 'B']],
                             ids=['default-selection', 'explicit-selection'])
    def test_the_span_covers_the_selected_datasets(self, data, datasets):
        """The span runs over every selected dataset, and a draw with the same
        selection gives all of its fields that one normalization."""
        both = np.concatenate([data['A']['z'].values, data['B']['z'].values])
        span = (both.min(), both.max())
        norm = General2DPlot(data).get_global_norm('z', datasets)
        assert (norm.vmin, norm.vmax) == span
        ax = General2DPlot(data).draw('x', 'y', 'z', datasets=datasets,
                                      draw_colorbar=False)
        assert [(mesh.norm.vmin, mesh.norm.vmax)
                for mesh in ax.collections] == [span, span]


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

    @pytest.mark.parametrize('elements, handles', [
        pytest.param(None, ['pcm'], id='default-is-the-colormesh'),
        pytest.param('scatter', ['scatter'], id='one-name'),
        pytest.param(('colormesh', 'contour'), ['pcm', 'contour'],
                     id='field-and-contour'),
        pytest.param(('contourf', 'scatter'), ['contourf', 'scatter'],
                     id='filled-contour-and-scatter'),
        pytest.param(('colormesh', 'contour', 'contourf', 'scatter'),
                     ['pcm', 'contour', 'contourf', 'scatter'], id='every-element'),
    ])
    def test_the_selected_elements_are_the_drawn_ones(self, elements, handles):
        """The registered handles are exactly the selected elements."""
        plot = General2DPlot(_frame())
        plot.draw('x', 'y', 'z', elements=elements, draw_colorbar=False)
        drawn = [key for key in ('pcm', 'contour', 'contourf', 'scatter')
                 if plot.get_handle(key) is not None]
        assert drawn == handles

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


class TestColorbarTargets:

    def test_a_selection_draws_one_colorbar_labeled_by_zlabel(self, data):
        """colorbar_targets picks the datasets that get a strip, and zlabel
        names it."""
        plot = General2DPlot(data)
        plot.draw('x', 'y', 'z', colorbar_targets=['A'],
                  zlabel='Signal strength')
        assert len(plot.caxs) == 1
        assert plot.caxs[0].get_ylabel() == 'Signal strength'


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

    @pytest.mark.parametrize('draw_colorbar', [True, False],
                             ids=['with-colorbars', 'without-colorbars'])
    def test_no_locator_and_the_long_label_fits(self, data, draw_colorbar):
        plot = General2DPlot(data)
        ax = plot.draw('x', 'y', 'z', ylabel=self.LONG_MATH,
                       draw_colorbar=draw_colorbar)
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
