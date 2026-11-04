"""Tests for TomographyPlot's map-driven styling."""
import matplotlib
matplotlib.use('Agg')

from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quickstats.plots import TomographyPlot
from tests.helpers import legend_texts


# the class dicts as declared, captured before any test draws
_STYLES_AT_IMPORT = deepcopy(TomographyPlot.STYLES)
_CONFIG_AT_IMPORT = deepcopy(TomographyPlot.CONFIG)
_COLOR_MAP_AT_IMPORT = deepcopy(TomographyPlot.COLOR_MAP)


def _frame(n=10, seed=0):
    rng = np.random.default_rng(seed)
    xlo = rng.uniform(0, 5, n)
    return pd.DataFrame({
        'xlo': xlo,
        'xhi': xlo + rng.uniform(0.5, 2.0, n),
        'y': rng.uniform(1e-3, 1.0, n),
    })


def _collection_reading(ax):
    collection = ax.collections[0]
    return {
        'color': matplotlib.colors.to_hex(collection.get_colors()[0]),
        'linewidth': collection.get_linewidths()[0],
        'alpha': collection.get_alpha(),
    }


@pytest.fixture
def data():
    return _frame()


class TestDefaults:

    def test_the_segments_span_their_rows(self, data):
        """Each row draws one segment running from its xlo to its xhi at its y."""
        ax = TomographyPlot(data).draw('xlo', 'xhi', 'y')
        assert len(ax.collections) == 1
        segments = ax.collections[0].get_segments()
        assert len(segments) == len(data)
        expected = [[[lo, y], [hi, y]] for lo, hi, y in
                    zip(data['xlo'], data['xhi'], data['y'])]
        assert np.allclose(np.asarray(segments), np.asarray(expected))

    def test_logy(self, data):
        ax = TomographyPlot(data).draw('xlo', 'xhi', 'y', logy=True)
        assert ax.get_yscale() == 'log'

    @pytest.mark.parametrize('logy', [False, True])
    def test_the_range_fits_the_segments(self, logy):
        frame = pd.DataFrame({'xlo': [1.0, 3.0], 'xhi': [2.0, 4.0],
                              'y': [0.01, 700.0]})
        ax = TomographyPlot(frame).draw('xlo', 'xhi', 'y', logy=logy,
                                        ypadlo=0.0, ypadhi=0.0)
        assert ax.get_xlim() == (1.0, 4.0)
        assert ax.get_ylim() == pytest.approx((0.01, 700.0))

    def test_a_registered_artist_enters_the_range(self, data):
        plot = TomographyPlot(data)
        plot.add_point(data['xhi'].max() + 5.0, data['y'].max() + 5.0)
        ax = plot.draw('xlo', 'xhi', 'y')
        assert ax.get_xlim()[1] == data['xhi'].max() + 5.0
        assert ax.get_ylim()[1] > data['y'].max() + 5.0

    def test_a_redraw_leaves_the_shared_state_intact(self, data):
        """A second draw keeps the user reading and mutates no shared dict."""
        styles = {'line_collection': {'linewidths': 4}}
        color_map = {'segment': 'b'}
        styles_before = _STYLES_AT_IMPORT
        config_before = _CONFIG_AT_IMPORT
        color_map_before = _COLOR_MAP_AT_IMPORT
        plotter = TomographyPlot(data, styles=styles, color_map=color_map)
        plotter.draw('xlo', 'xhi', 'y')
        plt.close('all')
        ax = plotter.draw('xlo', 'xhi', 'y')
        assert len(ax.collections) == 1
        assert ax.collections[0].get_linewidths()[0] == 4.0
        assert TomographyPlot.STYLES == styles_before
        assert TomographyPlot.CONFIG == config_before
        assert TomographyPlot.COLOR_MAP == color_map_before
        assert styles == {'line_collection': {'linewidths': 4}}
        assert color_map == {'segment': 'b'}


class TestSegmentStyles:
    """The segment colour, width and alpha resolve through the maps and the
    styles cascade at the one draw site."""

    @pytest.mark.parametrize('options, expected', [
        pytest.param({}, {'color': '#ff0000', 'linewidth': 1.0, 'alpha': None},
                     id='defaults'),
        pytest.param({'color_map': {'segment': 'b'}},
                     {'color': '#0000ff'}, id='color-map'),
        pytest.param({'styles': {'line_collection': {'linewidths': 4}}},
                     {'linewidth': 4.0}, id='base-styles'),
        pytest.param({'styles': {'line_collection': {'linewidths': 4},
                                 'segment.line_collection': {'linewidths': 7}}},
                     {'linewidth': 7.0}, id='domain-beats-base'),
        pytest.param({'styles_map': {'segment': {'line_collection': {'alpha': 0.3}}}},
                     {'alpha': 0.3}, id='styles-map'),
        # the mapped colour overwrites the same key instead of raising a
        # duplicate-kwarg TypeError
        pytest.param({'styles': {'line_collection': {'color': 'g'}}},
                     {'color': '#ff0000'}, id='mapped-color-overwrites-user-key'),
    ])
    def test_the_segment_reading(self, data, options, expected):
        ax = TomographyPlot(data, **options).draw('xlo', 'xhi', 'y')
        reading = _collection_reading(ax)
        assert {key: reading[key] for key in expected} == expected


class TestLegend:

    @pytest.mark.parametrize('options, expected', [
        # None: no legend artist at all, not an empty one
        pytest.param({}, None, id='unlabelled-draws-no-legend'),
        pytest.param({'label_map': {'segment': 'Scan windows'}},
                     ['Scan windows'], id='labelled'),
        pytest.param({'label_map': {'segment': 'Segments'},
                      'config': {'draw_legend': False}},
                     None, id='draw-legend-off'),
    ])
    def test_the_legend_entries(self, data, options, expected):
        ax = TomographyPlot(data, **options).draw('xlo', 'xhi', 'y')
        if expected is None:
            assert ax.get_legend() is None
        else:
            assert legend_texts(ax) == expected


class TestAxisRange:
    """The draw-time limits reach the central axis helper."""

    def test_the_limits_cover_the_segments_with_padding(self, data):
        ax = TomographyPlot(data).draw('xlo', 'xhi', 'y')
        assert ax.get_xlim() == (float(data['xlo'].min()), float(data['xhi'].max()))
        # the 5% pads are fractions of the padded span, not of the data span
        span = (data['y'].max() - data['y'].min()) / (1 - 0.05 - 0.05)
        assert ax.get_ylim() == pytest.approx(
            (data['y'].min() - 0.05 * span, data['y'].max() + 0.05 * span))

    def test_explicit_limits_win(self, data):
        ax = TomographyPlot(data).draw('xlo', 'xhi', 'y',
                                       xmin=-1.0, xmax=9.0,
                                       ymin=0.0, ymax=2.0)
        assert ax.get_xlim() == (-1.0, 9.0)
        assert ax.get_ylim() == (0.0, 2.0)


class TestValidation:

    def test_empty_dataframe_raises(self):
        with pytest.raises(ValueError, match='at least one row'):
            TomographyPlot(pd.DataFrame({'xlo': [], 'xhi': [], 'y': []}))

    @pytest.mark.parametrize('column', ['xlo', 'xhi', 'y'])
    @pytest.mark.parametrize('value', [np.nan, np.inf])
    def test_a_non_finite_value_is_refused(self, data, column, value):
        """A drawn column holding NaN or infinity is refused, naming the
        column and the row it sits in."""
        data.loc[2, column] = value
        with pytest.raises(ValueError,
                           match=f'"{column}" holds a non-finite value '
                                 f'at row 2'):
            TomographyPlot(data).draw('xlo', 'xhi', 'y')

    def test_a_non_finite_value_outside_the_drawn_columns_is_kept(self, data):
        """Only the columns being drawn are checked."""
        data['unused'] = np.nan
        ax = TomographyPlot(data).draw('xlo', 'xhi', 'y')
        assert len(ax.collections[0].get_segments()) == len(data)

    def test_an_inverted_row_draws_right_to_left(self, data):
        """A row whose xlo exceeds its xhi draws as given, without reordering."""
        data.loc[0, ['xlo', 'xhi']] = [3.0, 1.0]
        ax = TomographyPlot(data).draw('xlo', 'xhi', 'y')
        first = ax.collections[0].get_segments()[0]
        assert first[0][0] == 3.0 and first[1][0] == 1.0
