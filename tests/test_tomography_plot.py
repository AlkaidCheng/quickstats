"""Tests for TomographyPlot's map-driven styling."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import TomographyPlot


def _frame(n=10, seed=0):
    rng = np.random.default_rng(seed)
    xlo = rng.uniform(0, 5, n)
    return pd.DataFrame({
        'xlo': xlo,
        'xhi': xlo + rng.uniform(0.5, 2.0, n),
        'y': rng.uniform(1e-3, 1.0, n),
    })


@pytest.fixture
def data():
    return _frame()


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


class TestDefaults:

    def test_one_segment_per_row(self, data):
        ax = TomographyPlot(data).draw('xlo', 'xhi', 'y')
        assert len(ax.collections) == 1
        assert len(ax.collections[0].get_segments()) == len(data)

    def test_segments_are_red_with_unit_linewidth(self, data):
        ax = TomographyPlot(data).draw('xlo', 'xhi', 'y')
        collection = ax.collections[0]
        assert matplotlib.colors.to_hex(collection.get_colors()[0]) \
            == matplotlib.colors.to_hex('r')
        assert collection.get_linewidths()[0] == 1

    def test_no_legend_by_default(self, data):
        ax = TomographyPlot(data).draw('xlo', 'xhi', 'y')
        assert ax.get_legend() is None

    def test_logy(self, data):
        ax = TomographyPlot(data).draw('xlo', 'xhi', 'y', logy=True)
        assert ax.get_yscale() == 'log'

    def test_redraw_starts_clean(self, data):
        plotter = TomographyPlot(data)
        plotter.draw('xlo', 'xhi', 'y')
        ax = plotter.draw('xlo', 'xhi', 'y')
        assert len(ax.collections) == 1


class TestOverrides:

    def test_color_map_recolors_the_segments(self, data):
        plotter = TomographyPlot(data, color_map={'segment': 'b'})
        ax = plotter.draw('xlo', 'xhi', 'y')
        assert matplotlib.colors.to_hex(ax.collections[0].get_colors()[0]) \
            == matplotlib.colors.to_hex('b')

    def test_label_map_draws_the_legend(self, data):
        plotter = TomographyPlot(data, label_map={'segment': 'Scan windows'})
        ax = plotter.draw('xlo', 'xhi', 'y')
        legend = ax.get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == ['Scan windows']

    def test_base_styles_land_on_the_collection(self, data):
        plotter = TomographyPlot(data, styles={'line_collection': {'linewidths': 4}})
        ax = plotter.draw('xlo', 'xhi', 'y')
        assert ax.collections[0].get_linewidths()[0] == 4

    def test_domain_qualified_styles_beat_the_base_entry(self, data):
        plotter = TomographyPlot(data, styles={
            'line_collection': {'linewidths': 4},
            'segment.line_collection': {'linewidths': 7},
        })
        ax = plotter.draw('xlo', 'xhi', 'y')
        assert ax.collections[0].get_linewidths()[0] == 7

    def test_styles_map_beats_the_base_entry(self, data):
        plotter = TomographyPlot(
            data, styles_map={'segment': {'line_collection': {'alpha': 0.3}}})
        ax = plotter.draw('xlo', 'xhi', 'y')
        assert ax.collections[0].get_alpha() == 0.3

    def test_user_color_key_does_not_collide(self, data):
        # the mapped color overwrites the same key instead of raising a
        # duplicate-kwarg TypeError
        plotter = TomographyPlot(data, styles={'line_collection': {'color': 'g'}})
        ax = plotter.draw('xlo', 'xhi', 'y')
        assert matplotlib.colors.to_hex(ax.collections[0].get_colors()[0]) \
            == matplotlib.colors.to_hex('r')

    def test_no_shared_state_mutation(self, data):
        styles = {'line_collection': {'linewidths': 4}}
        color_map = {'segment': 'b'}
        plotter = TomographyPlot(data, styles=styles, color_map=color_map)
        plotter.draw('xlo', 'xhi', 'y')
        plotter.draw('xlo', 'xhi', 'y')
        assert styles == {'line_collection': {'linewidths': 4}}
        assert color_map == {'segment': 'b'}
        assert TomographyPlot.STYLES == {'line_collection': {'linewidths': 1}}
        assert TomographyPlot.COLOR_MAP == {'segment': 'r'}


class TestValidation:

    def test_non_dataframe_raises(self):
        with pytest.raises(TypeError, match='cannot read str as DataFrame'):
            TomographyPlot('not data')

    def test_empty_dataframe_raises(self):
        with pytest.raises(ValueError, match='at least one row'):
            TomographyPlot(pd.DataFrame({'xlo': [], 'xhi': [], 'y': []}))

def test_draw_legend_config_off(data):
    plot = TomographyPlot(data, label_map={'segment': 'Segments'},
                          config={'draw_legend': False})
    ax = plot.draw('xlo', 'xhi', 'y')
    assert ax.get_legend() is None
