"""Tests for BumpHunt1DPlot, the bump-hunt comparison plot."""
import matplotlib
matplotlib.use('Agg')

from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from quickstats.concepts.histogram1d import Histogram1D
from quickstats.plots import BumpHunt1DPlot
from tests.helpers import legend_texts


EDGES = np.linspace(0.0, 10.0, 11)


# the class dicts as declared, captured before any test draws
_STYLES_AT_IMPORT = deepcopy(BumpHunt1DPlot.STYLES)
_CONFIG_AT_IMPORT = deepcopy(BumpHunt1DPlot.CONFIG)
_COLOR_MAP_AT_IMPORT = deepcopy(BumpHunt1DPlot.COLOR_MAP)


def _hist(content):
    return Histogram1D(bin_content=np.asarray(content, dtype=float), bin_edges=EDGES)


@pytest.fixture
def hists():
    ref = np.full(10, 20.0)
    data = ref + np.array([0, 1, -1, 2, 5, 3, 0, -2, 1, 0], dtype=float)
    sig = (data - ref) / np.sqrt(ref)
    return _hist(data), _hist(ref), _hist(sig)


class TestMainPanel:

    def test_title_is_drawn(self, hists):
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref).draw(title='My Hunt')
        assert ax.get_title() == 'My Hunt'

    def test_show_error_off_drops_the_y_errors(self, hists):
        data, ref, _ = hists
        with_err = BumpHunt1DPlot(data, ref).draw()
        n_with = len(with_err.containers[0].lines[2])
        import matplotlib.pyplot as plt
        plt.close('all')
        without = BumpHunt1DPlot(data, ref).draw(show_error=False)
        n_without = len(without.containers[0].lines[2])
        assert n_without == n_with - 1

    @pytest.mark.parametrize('xerr, expected_half_width', [
        pytest.param(True, 0.5, id='on'),
        pytest.param(False, None, id='off'),
    ])
    def test_the_xerr_config_sets_the_horizontal_bars(self, hists, xerr,
                                                      expected_half_width):
        """The 'xerr' config gives the data points horizontal bars half a bin wide."""
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref, config={'xerr': xerr}).draw()
        bars = ax.containers[0].lines[2]
        if expected_half_width is None:
            assert len(bars) == 1
        else:
            segment = bars[0].get_segments()[0]
            assert (segment[1][0] - segment[0][0]) / 2 == expected_half_width

    def test_bump_edges_do_not_disturb_the_y_autoscale(self, hists):
        """The edges are axvlines in axis-fraction y, so they cannot enter
        the y-axis autoscale."""
        data, ref, _ = hists
        plain = BumpHunt1DPlot(data, ref).draw()
        plain_ylim = plain.get_ylim()
        import matplotlib.pyplot as plt
        plt.close('all')
        with_bump = BumpHunt1DPlot(data, ref).draw(bump_edge=(2.0, 4.0))
        assert with_bump.get_ylim() == plain_ylim

    def test_the_bump_edges_stand_at_the_requested_positions(self, hists):
        """The two bump edges are drawn at the requested x positions."""
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref).draw(bump_edge=(2.0, 4.0))
        edges = sorted(line.get_xdata()[0] for line in ax.lines
                       if len(set(line.get_xdata())) == 1)
        assert edges == [2.0, 4.0]

    def test_show_bump_off_hides_the_edges(self, hists):
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref).draw(bump_edge=(2.0, 4.0), show_bump=False)
        assert not [line for line in ax.lines if line.get_linestyle() == '--']

    @pytest.mark.parametrize('bump_edge', [
        pytest.param((4.0, 2.0), id='reversed'),
        pytest.param(3.0, id='scalar'),
    ])
    def test_invalid_bump_edge_raises(self, hists, bump_edge):
        data, ref, _ = hists
        with pytest.raises(ValueError, match='bump_edge'):
            BumpHunt1DPlot(data, ref).draw(bump_edge=bump_edge)

    def test_the_axis_limits_reach_the_main_panel(self, hists):
        """Explicit limits are taken as given on both axes."""
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref).draw(xmin=1.0, xmax=9.0,
                                            ymin=0.0, ymax=40.0)
        assert ax.get_xlim() == (1.0, 9.0)
        assert ax.get_ylim() == (0.0, 40.0)

    def test_the_y_pad_widens_the_main_panel(self, hists):
        """A ypad widens the main panel's y span against an unpadded draw."""
        data, ref, _ = hists
        plain = BumpHunt1DPlot(data, ref).draw()
        plain_ymin, plain_ymax = plain.get_ylim()
        plt.close('all')
        padded = BumpHunt1DPlot(data, ref).draw(ypad=0.5)
        padded_ymin, padded_ymax = padded.get_ylim()
        assert padded_ymax - padded_ymin > plain_ymax - plain_ymin


class TestResolution:
    """Colors, labels and styles resolve through the target maps under the
    data/ref/bump and significance.* grammar."""

    def test_color_map_reaches_the_data_points(self, hists):
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref, color_map={'data': 'b'}).draw()
        assert matplotlib.colors.to_hex(ax.containers[0].lines[0].get_color()) \
            == matplotlib.colors.to_hex('b')

    def test_significance_data_color_reaches_the_bins(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig,
                              color_map={'significance.data': 'g'})
        _, ax_significance = plot.draw()
        facecolor = ax_significance.patches[0].get_facecolor()
        assert matplotlib.colors.to_hex(facecolor) == matplotlib.colors.to_hex('g')

    def test_recoloring_ref_leaves_the_zero_line_gray(self, hists):
        # the explicit class 'significance.ref' entry is more specific than a
        # user 'ref', so the zero line does not inherit the reference color
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig, color_map={'ref': 'm'})
        _, ax_significance = plot.draw()
        zero_lines = [line for line in ax_significance.lines
                      if list(line.get_ydata()) == [0.0, 0.0]]
        assert matplotlib.colors.to_hex(zero_lines[0].get_color()) \
            == matplotlib.colors.to_hex('gray')

    def test_label_map_reaches_the_legend(self, hists):
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref, label_map={'ref': 'Background'}).draw()
        assert 'Background' in legend_texts(ax)

    def test_bump_line_style_reaches_the_edges(self, hists):
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref, styles={'bump.line': {'linestyle': ':'}}) \
            .draw(bump_edge=(2.0, 4.0))
        edge_styles = {line.get_linestyle() for line in ax.lines
                       if list(line.get_xdata()) in ([2.0, 2.0], [4.0, 4.0])}
        assert edge_styles == {':'}


class TestMaskedStyles:
    """The masked part of a data histogram masked before it is passed takes
    the errorbar entry of the masked domain, bare (masked.errorbar) or scoped
    to the data (data.masked.errorbar), and gets its own legend entry."""

    VISIBLE_X = [0.5, 1.5, 2.5, 6.5, 7.5, 8.5, 9.5]
    MASKED_X = [3.5, 4.5, 5.5]

    @staticmethod
    def _blinded(hists):
        """The fixture histograms with the data masked over (3, 6)."""
        data, ref, _ = hists
        data.mask((3.0, 6.0))
        return data, ref

    @pytest.mark.parametrize('styles', [
        pytest.param({'masked.errorbar': {'color': 'red', 'alpha': 0.5}}, id='bare'),
        pytest.param({'data.masked.errorbar': {'color': 'red', 'alpha': 0.5}}, id='scoped'),
    ])
    def test_the_masked_part_draws_in_the_masked_entry(self, hists, styles):
        """The masked bins draw as a second errorbar artist in the entry's
        styles, layered over the data points' styles, registered under
        'data.masked' and listed in the legend after the standard entries."""
        data, ref = self._blinded(hists)
        plot = BumpHunt1DPlot(data, ref, styles=styles)
        ax = plot.draw(bump_edge=(3.0, 6.0))
        visible, masked = ax.containers
        assert visible.lines[0].get_xdata() == pytest.approx(self.VISIBLE_X)
        assert masked.lines[0].get_xdata() == pytest.approx(self.MASKED_X)
        assert matplotlib.colors.to_hex(masked.lines[0].get_color()) == '#ff0000'
        assert masked.lines[0].get_alpha() == 0.5
        # the data entry's error bar width carries into the masked part
        assert masked.lines[2][0].get_linewidth()[0] == 2
        assert plot.get_handle('data.masked') is masked
        assert legend_texts(ax) == ['Data', 'Reference', 'Bump', 'Data (masked)']

    def test_the_masked_part_is_labeled_after_the_data(self, hists):
        """The masked entry reads '<data label> (masked)', or the
        'data.masked' label when one is mapped."""
        data, ref = self._blinded(hists)
        ax = BumpHunt1DPlot(data, ref, styles={'masked.errorbar': {'color': 'red'}},
                            label_map={'data': 'Observed'}).draw()
        assert legend_texts(ax) == ['Observed', 'Reference', 'Observed (masked)']
        plt.close('all')
        ax = BumpHunt1DPlot(data, ref, styles={'masked.errorbar': {'color': 'red'}},
                            label_map={'data.masked': 'Blinded'}).draw()
        assert legend_texts(ax) == ['Data', 'Reference', 'Blinded']

    @pytest.mark.parametrize('label_map, legend', [
        pytest.param({'data': None}, ['Reference'], id='no-label'),
        pytest.param({'data': None, 'masked': 'Blinded'}, ['Reference', 'Blinded'], id='plain-template'),
        pytest.param({'data': None, 'data.masked': 'Blinded'}, ['Reference', 'Blinded'], id='own-entry'),
    ])
    def test_data_without_a_label_labels_the_masked_part_by_its_own_entry(
            self, hists, label_map, legend):
        """Without a data label the masked part draws with no legend entry,
        unless a plain-text entry names it."""
        data, ref = self._blinded(hists)
        ax = BumpHunt1DPlot(data, ref, styles={'masked.errorbar': {'color': 'red'}},
                            label_map=label_map).draw()
        assert len(ax.containers) == 2
        assert legend_texts(ax) == legend

    def test_the_masked_part_naming_no_color_follows_the_data(self, hists):
        data, ref = self._blinded(hists)
        plot = BumpHunt1DPlot(data, ref, color_map={'data': 'b'},
                              styles={'masked.errorbar': {'alpha': 0.5}})
        plot.draw()
        masked = plot.get_handle('data.masked')
        assert matplotlib.colors.to_hex(masked.lines[0].get_color()) == '#0000ff'

    def test_without_an_entry_the_masked_bins_are_left_out(self, hists):
        """No masked.errorbar entry at any scope leaves the masked bins out,
        a mapped data color notwithstanding."""
        data, ref = self._blinded(hists)
        plot = BumpHunt1DPlot(data, ref, color_map={'data': 'b'})
        ax = plot.draw(bump_edge=(3.0, 6.0))
        assert len(ax.containers) == 1
        assert ax.containers[0].lines[0].get_xdata() == pytest.approx(self.VISIBLE_X)
        assert plot.get_handle('data.masked') is None
        assert legend_texts(ax) == ['Data', 'Reference', 'Bump']

    def test_an_unmasked_histogram_ignores_the_entry(self, hists):
        """An unmasked data histogram draws as one artist with no masked
        entry, whether or not a masked.errorbar entry is given."""
        data, ref, _ = hists
        plot = BumpHunt1DPlot(data, ref, styles={'masked.errorbar': {'color': 'red'}})
        ax = plot.draw(bump_edge=(3.0, 6.0))
        assert len(ax.containers) == 1
        assert len(ax.containers[0].lines[0].get_xdata()) == 10
        assert plot.get_handle('data.masked') is None
        assert legend_texts(ax) == ['Data', 'Reference', 'Bump']


class TestSignificancePanel:

    def test_significance_hist_style_reaches_the_artist(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig,
                              styles={'significance.data.hist': {'alpha': 0.9}})
        _, ax_significance = plot.draw()
        assert any(patch.get_alpha() == 0.9 for patch in ax_significance.patches)

    def test_a_redraw_leaves_the_shared_state_intact(self, hists):
        """Two draws on one instance repeat the class defaults and leave the
        class dicts untouched."""
        data, ref, sig = hists
        styles_before = _STYLES_AT_IMPORT
        config_before = _CONFIG_AT_IMPORT
        color_map_before = _COLOR_MAP_AT_IMPORT
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        plot.draw()
        plt.close('all')
        _, ax_significance = plot.draw()
        assert any(patch.get_alpha() == 0.5 for patch in ax_significance.patches)
        assert BumpHunt1DPlot.STYLES == styles_before
        assert BumpHunt1DPlot.CONFIG == config_before
        assert BumpHunt1DPlot.COLOR_MAP == color_map_before

    def test_zero_line_style_override_does_not_collide(self, hists):
        # a user entry carrying xmin/xmax must not collide with a splatted
        # literal in the zero-line axhline
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig,
                              styles={'significance.ref.line': {'xmin': 0.1, 'xmax': 0.9}})
        plot.draw()

    def test_zero_line_config_toggle(self, hists):
        data, ref, sig = hists
        _, ax_significance = BumpHunt1DPlot(
            data, ref, sig_hist=sig,
            config={'significance_ref': False}).draw()
        assert not ax_significance.lines

    def test_normalize_leaves_the_significance_untouched(self, hists):
        data, ref, sig = hists
        _, ax_significance = BumpHunt1DPlot(data, ref, sig_hist=sig).draw(normalize=True)
        ys = ax_significance.patches[0].get_xy()[:, 1]
        assert ys.max() == pytest.approx(sig.bin_content.max())
        assert ys.min() == pytest.approx(sig.bin_content.min())

    def test_logy_applies_to_the_main_panel_only(self, hists):
        """The significance panel is signed and centered on zero, so it must
        stay linear under logy."""
        data, ref, sig = hists
        ax, ax_significance = BumpHunt1DPlot(data, ref, sig_hist=sig).draw(logy=True)
        assert ax.get_yscale() == 'log'
        assert ax_significance.get_yscale() == 'linear'
        ymin, ymax = ax_significance.get_ylim()
        assert ymin < 0 < ymax

    def test_ratio_then_single_redraw_on_one_instance(self, hists):
        """A two-panel draw followed by a single-panel draw on the same
        instance must not corrupt the instance styles."""
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        plot.draw()
        ax = plot.draw(show_significance=False)
        assert not isinstance(ax, tuple)

    def test_show_significance_off_gives_a_single_panel(self, hists):
        data, ref, sig = hists
        ax = BumpHunt1DPlot(data, ref, sig_hist=sig).draw(show_significance=False)
        assert not isinstance(ax, tuple)

    def test_ylim_significance_lands(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        _, ax_significance = plot.draw(ylim_significance=(-3.0, 3.0))
        assert ax_significance.get_ylim() == (-3.0, 3.0)

    def test_a_registered_artist_enters_the_centered_range(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        plot.add_hline(9.0, axis_index=1)
        _, ax_significance = plot.draw()
        low, high = ax_significance.get_ylim()
        assert high > 9.0
        assert low == pytest.approx(-high)


class TestStandardIntake:
    """The histograms load through the standard dataset surface as the named
    datasets 'data', 'ref' and 'significance'."""

    def test_the_datasets_carry_the_role_names(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        assert plot.dataset_names == ['data', 'ref', 'significance']

    def test_the_significance_dataset_is_optional(self, hists):
        data, ref, _ = hists
        assert BumpHunt1DPlot(data, ref).dataset_names == ['data', 'ref']

    @pytest.mark.parametrize('role', ['ref', 'significance'])
    def test_mismatched_binning_raises(self, hists, role):
        """A histogram binned differently from the data is refused at intake."""
        data, ref, _ = hists
        other = Histogram1D(bin_content=np.full(5, 10.0),
                            bin_edges=np.linspace(0.0, 10.0, 6))
        kwargs = {'ref_hist': other} if role == 'ref' \
            else {'ref_hist': ref, 'sig_hist': other}
        with pytest.raises(ValueError, match='binning'):
            BumpHunt1DPlot(data, **kwargs)

    def test_load_data_replaces_the_histograms(self, hists):
        data, ref, _ = hists
        plot = BumpHunt1DPlot(data, ref)
        plot.load_data({'data': _hist(np.full(10, 5.0)), 'ref': ref})
        ax = plot.draw()
        y = ax.containers[0].lines[0].get_ydata()
        assert list(y) == [5.0] * 10

    @pytest.mark.parametrize('payload, match', [
        pytest.param(lambda data, ref: {'data': data, 'ref': ref, 'signal': data},
                     'unknown dataset', id='unknown-role'),
        pytest.param(lambda data, ref: {'data': data},
                     'missing required', id='missing-required'),
    ])
    def test_a_reload_naming_the_wrong_roles_is_rejected(self, hists, payload, match):
        """A reload payload naming no role, or missing a required one, is refused."""
        data, ref, _ = hists
        plot = BumpHunt1DPlot(data, ref)
        with pytest.raises(ValueError, match=match):
            plot.load_data(payload(data, ref))

    def test_a_rejected_reload_keeps_the_loaded_data(self, hists):
        data, ref, _ = hists
        plot = BumpHunt1DPlot(data, ref)
        with pytest.raises(ValueError):
            plot.load_data({'data': data})
        assert plot.dataset_names == ['data', 'ref']
        plot.draw()


class TestPanelLegends:
    """The main panel legends itself; the significance panel repeats those
    objects, so its legend is opt-in through 'significance.draw_legend'."""

    @pytest.mark.parametrize('config, main, panel', [
        pytest.param({}, ['Data', 'Reference', 'Bump'], None, id='default'),
        pytest.param({'significance.draw_legend': True},
                     ['Data', 'Reference', 'Bump'], ['Significance', 'Bump'],
                     id='panel-on'),
        pytest.param({'draw_legend': False}, None, None, id='global-off'),
        pytest.param({'draw_legend': False, 'significance.draw_legend': True},
                     None, ['Significance', 'Bump'], id='panel-outranks-global'),
    ])
    def test_the_two_panels_legends(self, hists, config, main, panel):
        """The scoped 'significance.draw_legend' entry outranks the global one."""
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig, config=config)
        ax, ax_significance = plot.draw(bump_edge=(3.0, 6.0))
        for axes, expected in ((ax, main), (ax_significance, panel)):
            if expected is None:
                assert axes.get_legend() is None
            else:
                assert legend_texts(axes) == expected

    def test_a_labeled_artist_trails_the_default_legend(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        plot.add_hline(22.0, label='Threshold')
        ax, _ = plot.draw(bump_edge=(2.0, 4.0))
        assert legend_texts(ax) == ['Data', 'Reference', 'Bump', 'Threshold']

    def test_the_panel_handles_stay_registered_when_unlabelled(self, hists):
        # the legend is off, not the handles: drawing one on that axis
        # afterwards still finds them
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        _, ax_significance = plot.draw(bump_edge=(3.0, 6.0))
        assert ax_significance.get_legend() is None
        plot.draw_legend(ax_significance)
        assert legend_texts(ax_significance) == ['Significance', 'Bump']

    @pytest.mark.parametrize('handle, expected_type', [
        pytest.param('line', Line2D, id='line'),
        pytest.param('box', Rectangle, id='box'),
    ])
    def test_the_polygon_legend_handle_shapes_the_ref_swatch(self, hists, handle,
                                                             expected_type):
        """The 'polygon_legend_handle' config picks the artist of the reference swatch."""
        data, ref, _ = hists
        plot = BumpHunt1DPlot(data, ref,
                              config={'polygon_legend_handle': handle})
        ax = plot.draw()
        reference = ax.get_legend().legend_handles[1]
        assert type(reference) is expected_type
