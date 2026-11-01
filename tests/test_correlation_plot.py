"""Tests for CorrelationPlot's style routing."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import Normalize

from quickstats.plots import CorrelationPlot


@pytest.fixture
def data():
    values = np.corrcoef(np.random.default_rng(0).normal(size=(4, 50)))
    return pd.DataFrame(values, columns=list('abcd'), index=list('abcd'))


@pytest.fixture
def corr():
    return pd.DataFrame(
        np.array([[1.0, -0.4, 0.2],
                  [-0.4, 1.0, 0.6],
                  [0.2, 0.6, 1.0]]),
        columns=['a', 'b', 'c'], index=['a', 'b', 'c'],
    )


class TestColorbarStyles:
    """The colorbar axes is derived at the draw site and assigned on the
    styles copy, so a user 'colorbar' entry never collides."""

    def test_a_user_cax_does_not_collide(self, data):
        plot = CorrelationPlot(data, styles={'colorbar': {'cax': None}})
        plot.draw(draw_colorbar=True)
        # the derived divider axes wins: the figure holds matrix + colorbar
        assert len(plot.figure.axes) == 2


class TestMatshowRange:
    """The color range flows through the 'matshow' styles entry; the draw
    arguments are sentinels that override it only when given."""

    @pytest.mark.parametrize('styles, draw_kwargs, expected', [
        pytest.param({}, {}, (-1.0, 1.0), id='class-default'),
        pytest.param({'matshow': {'vmin': 0.0, 'vmax': 0.5}}, {}, (0.0, 0.5),
                     id='user-styles-range'),
        pytest.param({'matshow': {'norm': Normalize(-0.5, 0.5)}}, {},
                     (-0.5, 0.5), id='user-styles-norm'),
        pytest.param({'matshow': {'vmin': 0.0, 'vmax': 0.5}},
                     {'vmin': -2.0, 'vmax': 2.0}, (-2.0, 2.0),
                     id='draw-arguments-win'),
        pytest.param({}, {'norm': Normalize(-0.5, 0.5)}, (-0.5, 0.5),
                     id='norm-argument-drops-the-plain-limits'),
    ])
    def test_the_color_range(self, corr, styles, draw_kwargs, expected):
        ax = CorrelationPlot(corr, styles=styles).draw(**draw_kwargs)
        assert ax.images[0].get_clim() == expected

    def test_the_cmap_argument_overrides_the_styles_entry(self, corr):
        ax = CorrelationPlot(corr).draw(cmap='viridis')
        assert ax.images[0].get_cmap().name == 'viridis'


class TestTickLength:
    """The invisible ticks are the 'axis' styles declaration, so a user
    override reaches the render."""

    def test_default_ticks_invisible(self, corr):
        ax = CorrelationPlot(corr).draw()
        for tick in ax.xaxis.get_major_ticks() + ax.yaxis.get_major_ticks():
            assert tick.tick1line.get_markersize() == 0

    def test_user_tick_length_override(self, corr):
        plot = CorrelationPlot(corr, styles={'axis': {'major_length': 5}})
        ax = plot.draw()
        assert ax.xaxis.get_major_ticks()[0].tick1line.get_markersize() == 5
        assert ax.yaxis.get_major_ticks()[0].tick1line.get_markersize() == 5


def colorbar_axes(ax):
    fig = ax.figure
    fig.canvas.draw()
    caxs = [axes for axes in fig.axes if axes is not ax]
    assert len(caxs) == 1
    return caxs[0]


class TestColorbarAxesStyles:
    """The colorbar-axes geometry is a styles entry ('axis_divider'), not a
    config value, so it rides the standard styles surface."""

    def test_the_default_geometry_in_inches(self, corr):
        ax = CorrelationPlot(corr).draw(draw_colorbar=True)
        cax = colorbar_axes(ax)
        width, height = ax.figure.get_size_inches()
        matrix, strip = ax.get_position(), cax.get_position()
        # the default strip: 0.05 in from the matrix, 5% of its width,
        # spanning its full height
        assert (strip.x0 - matrix.x1) * width == pytest.approx(0.05, abs=1e-6)
        assert strip.width * width == pytest.approx(
            0.05 * matrix.width * width, abs=1e-6)
        assert strip.y0 == pytest.approx(matrix.y0, abs=1e-9)
        assert strip.height == pytest.approx(matrix.height, abs=1e-9)

    def test_a_styles_override_reshapes_the_axes(self, corr):
        default_ax = CorrelationPlot(corr).draw(draw_colorbar=True)
        default_width = colorbar_axes(default_ax).get_position().width
        wide_ax = CorrelationPlot(
            corr, styles={'axis_divider': {'size': '10%'}}
        ).draw(draw_colorbar=True)
        wide_width = colorbar_axes(wide_ax).get_position().width
        assert wide_width == pytest.approx(2 * default_width, rel=0.05)


class TestValueText:
    """The printed cell values take their precision, size and color from the
    draw arguments over the 'values' styles entry."""

    def test_the_values_are_printed_at_the_requested_precision(self, corr):
        ax = CorrelationPlot(corr).draw(value_precision=3)
        assert '-0.400' in [t.get_text() for t in ax.texts]

    def test_show_values_off_prints_nothing(self, corr):
        ax = CorrelationPlot(corr).draw(show_values=False)
        assert not ax.texts

    def test_an_explicit_value_color_paints_every_cell(self, corr):
        ax = CorrelationPlot(corr).draw(value_color='magenta')
        assert {t.get_color() for t in ax.texts} == {'magenta'}

    def test_the_auto_contrast_gives_the_cells_distinct_colors(self, corr):
        ax = CorrelationPlot(corr).draw()
        assert len({t.get_color() for t in ax.texts}) > 1

    def test_the_value_size_overrides_the_styles_entry(self, corr):
        ax = CorrelationPlot(corr, styles={'values': {'fontsize': 12}}) \
            .draw(value_size=7)
        assert {t.get_fontsize() for t in ax.texts} == {7.0}

    def test_the_label_size_overrides_the_ticklabel_styles(self, corr):
        ax = CorrelationPlot(corr).draw(label_size=9)
        assert {t.get_fontsize() for t in ax.get_xticklabels()} == {9.0}


class TestGridlines:
    """The cell separators are drawn from the 'gridline' styles entry under
    the 'draw_gridlines' config."""

    @pytest.mark.parametrize('config, expected', [
        pytest.param({}, 4, id='on'),
        pytest.param({'draw_gridlines': False}, 0, id='off'),
    ])
    def test_the_cell_separators(self, corr, config, expected):
        ax = CorrelationPlot(corr, config=config).draw()
        assert len(ax.lines) == expected

    def test_the_gridline_styles_reach_the_lines(self, corr):
        ax = CorrelationPlot(
            corr, styles={'gridline': {'linestyle': '-.'}}).draw()
        assert {line.get_linestyle() for line in ax.lines} == {'-.'}


class TestLabelResolution:
    """The colorbar and tick labels resolve through get_target_label, so
    map entries and templates reach the render."""

    def test_mapped_tick_labels_render(self, corr):
        plot = CorrelationPlot(corr, label_map={'a': 'Var A [GeV]'})
        ax = plot.draw()
        assert 'Var A [GeV]' in [t.get_text() for t in ax.get_xticklabels()]

    def test_the_colorbar_label_resolves_from_the_map(self, corr):
        plot = CorrelationPlot(corr, label_map={'colorbar': 'Corr'})
        ax = plot.draw(draw_colorbar=True)
        labels = [a.get_ylabel() for a in ax.figure.axes if a is not ax]
        assert 'Corr' in labels


class TestTitle:
    """The title is drawn with the axis labels, styled by the ``title``
    styles entry."""

    def test_the_title_argument_sets_the_title(self, corr):
        ax = CorrelationPlot(corr).draw(title='Correlation')
        assert ax.get_title() == 'Correlation'
        assert ax.title.get_fontsize() == 24

    def test_no_title_by_default(self, corr):
        assert CorrelationPlot(corr).draw().get_title() == ''

    def test_the_title_styles_reach_the_title(self, corr):
        plot = CorrelationPlot(corr, styles={'title': {'fontsize': 30, 'color': 'red'}})
        ax = plot.draw(title='Correlation')
        assert ax.title.get_fontsize() == 30
        assert ax.title.get_color() == 'red'


class TestMatrixLayout:
    """The figure sizes itself: every cell measures cell_size inches, the
    margins grow until the labels sit inside the figure, and the colorbar
    occupies its own margin strip without shrinking the matrix."""

    LONG_NAMES = ['ATLAS_JES_EffectiveNP_Detector1',
                  'ATLAS_FT_EFF_extrapolation_from_charm',
                  'ATLAS_MUON_SAGITTA_DATASTAT',
                  'alpha_SysMET_SoftTrk_ResoPerp']

    @classmethod
    def _long_corr(cls):
        n = len(cls.LONG_NAMES)
        values = np.corrcoef(np.random.default_rng(1).normal(size=(n, 50)))
        return pd.DataFrame(values, columns=cls.LONG_NAMES,
                            index=cls.LONG_NAMES)

    @staticmethod
    def _axes_inches(ax):
        width, height = ax.figure.get_size_inches()
        bounds = ax.get_position()
        return bounds.width * width, bounds.height * height

    @staticmethod
    def _label_extents(ax, extra=()):
        figure = ax.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        artists = (ax.get_xticklabels() + ax.get_yticklabels()
                   + [ax.xaxis.label, ax.yaxis.label, ax.title, *extra])
        return np.array([
            artist.get_window_extent(renderer).extents
            for artist in artists
            if artist.get_visible() and artist.get_text()
        ]) / figure.dpi

    @pytest.mark.parametrize('rows, config, draw_kwargs, expected', [
        pytest.param(slice(None), {}, {}, (2.25, 2.25), id='default'),
        pytest.param(slice(None), {'cell_size': 1.2}, {}, (3.6, 3.6),
                     id='cell-size'),
        pytest.param(slice(0, 2), {}, {}, (2.25, 1.5), id='non-square'),
        # the colorbar takes a new margin strip instead of the matrix
        pytest.param(slice(None), {}, {'draw_colorbar': True}, (2.25, 2.25),
                     id='with-colorbar'),
    ])
    def test_cells_measure_the_configured_size(self, corr, rows, config,
                                               draw_kwargs, expected):
        ax = CorrelationPlot(corr.iloc[rows, :], config=config).draw(**draw_kwargs)
        assert self._axes_inches(ax) == pytest.approx(expected, abs=1e-6)

    @pytest.mark.parametrize('config, draw_kwargs, with_colorbar, inside', [
        pytest.param({}, {'title': 'NP correlations', 'xlabel': 'Parameter',
                          'ylabel': 'Parameter'}, False, True, id='matrix'),
        pytest.param({}, {'draw_colorbar': True}, True, True,
                     id='with-colorbar'),
        # the long names overflow the seed margins when nothing fits them
        pytest.param({'autofit_labels': False}, {}, False, False,
                     id='autofit-off'),
    ])
    def test_the_labels_stay_inside_the_figure(self, config, draw_kwargs,
                                               with_colorbar, inside):
        plot = CorrelationPlot(self._long_corr(),
                               label_map={'colorbar': 'Correlation'},
                               config=config)
        ax = plot.draw(**draw_kwargs)
        extra = ()
        if with_colorbar:
            cax = colorbar_axes(ax)
            extra = cax.get_yticklabels() + [cax.yaxis.label]
        boxes = self._label_extents(ax, extra=extra)
        width, height = ax.figure.get_size_inches()
        if inside:
            assert boxes[:, 0].min() >= 0.1 - 1e-6
            assert boxes[:, 1].min() >= 0.1 - 1e-6
            assert boxes[:, 2].max() <= width - 0.1 + 1e-6
            assert boxes[:, 3].max() <= height - 0.1 + 1e-6
        else:
            assert boxes[:, 0].min() < 0

    def test_the_margin_pad_widens_the_clearance(self):
        plot = CorrelationPlot(self._long_corr(), config={'margin_pad': 0.5})
        ax = plot.draw()
        boxes = self._label_extents(ax)
        assert boxes[:, 0].min() >= 0.5 - 1e-6

    def test_a_non_positive_cell_size_is_refused(self, corr):
        plot = CorrelationPlot(corr, config={'cell_size': 0})
        with pytest.raises(ValueError, match='cell_size'):
            plot.draw()

    def test_an_unknown_divider_position_is_refused(self, corr):
        plot = CorrelationPlot(
            corr, styles={'axis_divider': {'position': 'diagonal'}})
        with pytest.raises(ValueError, match='position'):
            plot.draw(draw_colorbar=True)

    def test_a_bottom_colorbar_spans_the_matrix_width(self, corr):
        plot = CorrelationPlot(
            corr,
            styles={'axis_divider': {'position': 'bottom', 'pad': 0.6},
                    'colorbar': {'orientation': 'horizontal'}},
        )
        ax = plot.draw(draw_colorbar=True)
        cax = colorbar_axes(ax)
        matrix, strip = ax.get_position(), cax.get_position()
        height = ax.figure.get_size_inches()[1]
        assert strip.x0 == pytest.approx(matrix.x0, abs=1e-9)
        assert strip.width == pytest.approx(matrix.width, abs=1e-9)
        assert (matrix.y0 - strip.y1) * height == pytest.approx(0.6, abs=1e-6)
