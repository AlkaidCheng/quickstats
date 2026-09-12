"""Tests for MultiPanel1DPlot's column model: panels from yattribs,
datasets overlaid per panel, legends, error bands, titles, and per-panel
argument validation."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import MultiPanel1DPlot
from tests.helpers import legend_texts


@pytest.fixture
def scan():
    x = np.linspace(-2, 2, 21)
    return pd.DataFrame({'mu': x, 'qmu': x ** 2, 'alt': np.abs(x)})


@pytest.fixture
def frame():
    return pd.DataFrame({'x': [1.0, 2.0, 3.0],
                         'y': [1.0, 4.0, 9.0],
                         'z': [2.0, 3.0, 4.0]})


class TestPanelModel:
    """The panels follow the yattribs columns — one per column — and the
    drawn datasets overlay in every panel."""

    @pytest.mark.parametrize('yattribs, panels', [
        pytest.param('qmu', 1, id='one-column'),
        pytest.param(['qmu', 'alt'], 2, id='two-columns'),
    ])
    def test_the_panels_follow_the_yattribs_columns(self, scan, yattribs, panels):
        """One panel is drawn per `yattribs` column; a bare column name draws a single panel."""
        axes = MultiPanel1DPlot(scan).draw('mu', yattribs)
        assert len(axes) == panels
        assert all(ax.lines for ax in axes)

    def test_every_dataset_overlays_in_every_panel(self, scan):
        plot = MultiPanel1DPlot({'a': scan, 'b': scan})
        axes = plot.draw('mu', ['qmu', 'alt'])
        assert len(axes) == 2
        assert len(axes[0].lines) == 2 and len(axes[1].lines) == 2

    def test_an_unknown_dataset_raises(self, scan):
        plot = MultiPanel1DPlot({'a': scan, 'b': scan})
        with pytest.raises(ValueError, match="'nope'"):
            plot.draw('mu', 'qmu', datasets=['nope'])

    def test_a_repeated_column_draws_its_own_panel(self, frame):
        # the same quantity may fill several panels (e.g. with different
        # dataset subsets per panel); columns do not key the legends
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'y'], datasets=[['a', 'b'], ['b']])
        assert len(axes[0].lines) == 2 and len(axes[1].lines) == 1


class TestPanelLegends:
    """Each panel legends its own labeled entries by default; a
    panel-scoped map key reaches that panel alone."""

    def test_default_draw_legends_every_panel(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'z'])
        assert legend_texts(axes[0]) == ['a', 'b']
        assert legend_texts(axes[1]) == ['a', 'b']

    def test_label_map_labels_panel_entries(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame},
                                label_map={'a': 'Dataset A', 'b': 'Dataset B'})
        axes = plot.draw('x', ['y', 'z'], datasets=['a'])
        assert legend_texts(axes[0]) == ['Dataset A']
        assert legend_texts(axes[1]) == ['Dataset A']

    def test_a_panel_scoped_color_reaches_one_panel_only(self, frame):
        plot = MultiPanel1DPlot({'a': frame},
                                color_map={'axis_0.a': 'purple'})
        axes = plot.draw('x', ['y', 'z'])
        assert axes[0].lines[0].get_color() == 'purple'
        assert axes[1].lines[0].get_color() != 'purple'


class TestPanelErrors:
    """The error columns are per-panel arguments: a list bands the panels
    that name a column, a single name bands every panel."""

    @pytest.mark.parametrize('offset_error, columns', [
        pytest.param(False, {'lo': [1.8, 2.8, 3.8], 'hi': [2.3, 3.3, 4.3]}, id='absolute'),
        pytest.param(True, {'lo': [0.2] * 3, 'hi': [0.3] * 3}, id='offset'),
    ])
    def test_the_error_columns_band_the_panel_they_name(self, frame,
                                                        offset_error, columns):
        """Only the panel naming an error column is banded, by absolute
        positions around the value or by offsets from it."""
        edges = (1.8, 2.3)
        frame = frame.assign(**columns)
        plot = MultiPanel1DPlot({'a': frame})
        axes = plot.draw('x', ['y', 'z'],
                         yerrloattribs=[None, 'lo'], yerrhiattribs=[None, 'hi'],
                         offset_error=offset_error)
        assert not axes[0].collections
        band, = axes[1].collections
        vertices = band.get_paths()[0].vertices
        at_first = np.round(vertices[vertices[:, 0] == 1.0][:, 1], 3)
        assert (at_first.min(), at_first.max()) == edges

    def test_one_error_column_name_applies_to_every_panel(self, frame):
        """A single error column name broadcasts, banding every panel; the
        absolute positions enclose both panels' values."""
        frame = frame.assign(lo=[0.5, 2.5, 3.5], hi=[2.5, 4.5, 9.5])
        plot = MultiPanel1DPlot({'a': frame})
        axes = plot.draw('x', ['y', 'z'], yerrloattribs='lo',
                         yerrhiattribs='hi')
        assert [len(ax.collections) for ax in axes] == [1, 1]


class TestPerPanelValidation:
    """Every per-panel argument is either a scalar (broadcast) or a list of
    one entry per panel; a wrong-length list raises instead of truncating."""

    @pytest.mark.parametrize('logys, scales', [
        pytest.param(True, ['log', 'log'], id='scalar-broadcasts'),
        pytest.param([True, False], ['log', 'linear'], id='one-entry-per-panel'),
    ])
    def test_a_per_panel_argument_broadcasts_or_applies_in_order(
            self, frame, logys, scales):
        """A scalar reaches every panel; a list applies one entry per panel, in order."""
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        axes = plot.draw('x', ['y', 'z'], logys=logys)
        assert [ax.get_yscale() for ax in axes] == scales

    @pytest.mark.parametrize('kwargs, match', [
        pytest.param({'logys': [True]},
                     r'`logys` must be a boolean.*`yattribs`', id='logys-too-short'),
        pytest.param({'logys': [True, True, True]},
                     r'`logys` must be a boolean.*`yattribs`', id='logys-too-long'),
        pytest.param({'ymins': [0.0]}, '`ymins` must be a number', id='ymins'),
        pytest.param({'ylabels': ['only one']}, '`ylabels` must be a string',
                     id='ylabels'),
    ])
    def test_a_wrong_length_per_panel_argument_raises(self, frame, kwargs, match):
        """A list of the wrong length raises, naming the argument and the type it takes."""
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        with pytest.raises(ValueError, match=match):
            plot.draw('x', ['y', 'z'], **kwargs)

    def test_matched_lengths_draw(self, frame):
        plot = MultiPanel1DPlot({'A': frame, 'B': frame})
        axes = plot.draw('x', ['y', 'z'],
                         ylabels=['top', 'bottom'], ymins=[0.0, 0.0],
                         ymaxs=[10.0, 10.0])
        assert [ax.get_ylabel() for ax in axes] == ['top', 'bottom']


class TestPanelTitle:
    """The title belongs to the panel column as a whole, not to each panel."""

    def test_the_title_sits_above_the_first_panel_only(self, frame):
        """A title is drawn above the first panel and nowhere else."""
        plot = MultiPanel1DPlot({'a': frame})
        axes = plot.draw('x', ['y', 'z'], title='Scan')
        assert [ax.get_title() for ax in axes] == ['Scan', '']


class TestTwoPanelParity:
    """The polish aligning MultiPanel with the retired two-panel class:
    bottom-only xlabel, the 0.3 default y padding, and the per-panel
    datasets form."""

    def test_xlabel_lands_on_the_last_panel_only(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'z'], xlabel='mass')
        assert [ax.get_xlabel() for ax in axes] == ['', 'mass']

    def test_y_padding_defaults_to_a_fraction(self, frame):
        plot = MultiPanel1DPlot({'a': frame})
        padded = plot.draw('x', 'y')[0].get_ylim()
        plot = MultiPanel1DPlot({'a': frame})
        tight = plot.draw('x', 'y', ypads=0.0)[0].get_ylim()
        assert padded[1] > tight[1]

    def test_a_bare_name_entry_means_a_one_dataset_panel(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'z'], datasets=['a', ['a', 'b']])
        assert len(axes[0].lines) == 1 and len(axes[1].lines) == 2

    def test_a_flat_selection_still_overlays_every_panel(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        axes = plot.draw('x', ['y', 'z'], datasets=['b'])
        assert len(axes[0].lines) == 1 and len(axes[1].lines) == 1

    def test_a_wrong_length_per_panel_selection_raises(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        with pytest.raises(ValueError, match='one entry per `yattribs`'):
            plot.draw('x', ['y', 'z'], datasets=[['a'], ['b'], ['a']])

    def test_an_unknown_name_in_a_per_panel_entry_raises(self, frame):
        plot = MultiPanel1DPlot({'a': frame, 'b': frame})
        with pytest.raises(ValueError, match="'nope'"):
            plot.draw('x', ['y', 'z'], datasets=[['a'], ['nope']])
