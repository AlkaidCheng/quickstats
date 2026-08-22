"""Tests for BumpHunt1DPlot, the bump-hunt comparison plot."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from quickstats.concepts.histogram1d import Histogram1D
from quickstats.plots import BumpHunt1DPlot


EDGES = np.linspace(0.0, 10.0, 11)


def _hist(content):
    return Histogram1D(bin_content=np.asarray(content, dtype=float), bin_edges=EDGES)


@pytest.fixture
def hists():
    ref = np.full(10, 20.0)
    data = ref + np.array([0, 1, -1, 2, 5, 3, 0, -2, 1, 0], dtype=float)
    sig = (data - ref) / np.sqrt(ref)
    return _hist(data), _hist(ref), _hist(sig)


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def _legend_texts(ax):
    legend = ax.get_legend()
    if legend is None:
        return []
    return [text.get_text() for text in legend.get_texts()]


class TestMainPanel:

    def test_single_panel_draw(self, hists):
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref).draw()
        assert not isinstance(ax, tuple)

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

    def test_show_bump_off_hides_the_edges(self, hists):
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref).draw(bump_edge=(2.0, 4.0), show_bump=False)
        assert not [line for line in ax.lines if line.get_linestyle() == '--']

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

    def test_invalid_bump_edge_raises(self, hists):
        data, ref, _ = hists
        with pytest.raises(ValueError, match='bump_edge'):
            BumpHunt1DPlot(data, ref).draw(bump_edge=(4.0, 2.0))
        with pytest.raises(ValueError, match='bump_edge'):
            BumpHunt1DPlot(data, ref).draw(bump_edge=3.0)

    def test_non_histogram_input_raises(self, hists):
        # the standard dataset reader refuses the input, naming its key
        data, ref, _ = hists
        with pytest.raises(TypeError, match=r"data\['ref'\]"):
            BumpHunt1DPlot(data, [1, 2, 3])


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
        assert 'Background' in _legend_texts(ax)

    def test_bump_line_style_reaches_the_edges(self, hists):
        data, ref, _ = hists
        ax = BumpHunt1DPlot(data, ref, styles={'bump.line': {'linestyle': ':'}}) \
            .draw(bump_edge=(2.0, 4.0))
        edge_styles = {line.get_linestyle() for line in ax.lines
                       if list(line.get_xdata()) in ([2.0, 2.0], [4.0, 4.0])}
        assert edge_styles == {':'}


class TestSignificancePanel:

    def test_the_panel_draws_without_crashing(self, hists):
        data, ref, sig = hists
        result = BumpHunt1DPlot(data, ref, sig_hist=sig).draw()
        assert isinstance(result, tuple) and len(result) == 2

    def test_significance_hist_style_reaches_the_artist(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig,
                              styles={'significance.data.hist': {'alpha': 0.9}})
        _, ax_significance = plot.draw()
        assert any(patch.get_alpha() == 0.9 for patch in ax_significance.patches)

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

    def test_class_styles_not_mutated(self, hists):
        data, ref, sig = hists
        before = dict(BumpHunt1DPlot.STYLES['significance.data.hist'])
        BumpHunt1DPlot(data, ref, sig_hist=sig).draw()
        assert dict(BumpHunt1DPlot.STYLES['significance.data.hist']) == before


class TestLegend:
    """The default legend lists the main-panel targets plus labeled artists
    on the main panel; significance-panel handles are scoped to their axis."""

    def test_default_legend_lists_the_main_panel_only(self, hists):
        data, ref, sig = hists
        ax, _ = BumpHunt1DPlot(data, ref, sig_hist=sig).draw(bump_edge=(2.0, 4.0))
        assert _legend_texts(ax) == ['Data', 'Reference', 'Bump']

    def test_labeled_artist_trails_the_default_legend(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        plot.add_hline(22.0, label='Threshold')
        ax, _ = plot.draw(bump_edge=(2.0, 4.0))
        assert _legend_texts(ax) == ['Data', 'Reference', 'Bump', 'Threshold']

    def test_significance_handles_legend_on_their_axis(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        _, ax_significance = plot.draw(bump_edge=(2.0, 4.0))
        plot.draw_legend(ax_significance)
        texts = _legend_texts(ax_significance)
        assert texts == ['Significance', 'Bump']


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

    def test_mismatched_ref_binning_raises(self, hists):
        data, _, _ = hists
        other = Histogram1D(bin_content=np.full(5, 10.0),
                            bin_edges=np.linspace(0.0, 10.0, 6))
        with pytest.raises(ValueError, match='binning'):
            BumpHunt1DPlot(data, other)

    def test_mismatched_significance_binning_raises(self, hists):
        data, ref, _ = hists
        other = Histogram1D(bin_content=np.full(5, 1.0),
                            bin_edges=np.linspace(0.0, 10.0, 6))
        with pytest.raises(ValueError, match='binning'):
            BumpHunt1DPlot(data, ref, sig_hist=other)

    def test_load_data_replaces_the_histograms(self, hists):
        data, ref, _ = hists
        plot = BumpHunt1DPlot(data, ref)
        plot.load_data({'data': _hist(np.full(10, 5.0)), 'ref': ref})
        ax = plot.draw()
        y = ax.containers[0].lines[0].get_ydata()
        assert list(y) == [5.0] * 10

    def test_a_key_naming_no_role_is_rejected(self, hists):
        data, ref, _ = hists
        plot = BumpHunt1DPlot(data, ref)
        with pytest.raises(ValueError, match='unknown dataset'):
            plot.load_data({'data': data, 'ref': ref, 'signal': data})

    def test_a_missing_required_dataset_is_rejected(self, hists):
        data, ref, _ = hists
        plot = BumpHunt1DPlot(data, ref)
        with pytest.raises(ValueError, match='missing required'):
            plot.load_data({'data': data})

    def test_a_rejected_reload_keeps_the_loaded_data(self, hists):
        data, ref, _ = hists
        plot = BumpHunt1DPlot(data, ref)
        with pytest.raises(ValueError):
            plot.load_data({'data': data})
        assert plot.dataset_names == ['data', 'ref']
        plot.draw()


class TestSignificanceLimits:
    """The significance panel's ylim option flows through the central axis
    helper; without it the panel centralizes around zero."""

    def test_ylim_significance_lands(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        _, ax_significance = plot.draw(ylim_significance=(-3.0, 3.0))
        assert ax_significance.get_ylim() == (-3.0, 3.0)


class TestPanelLegends:
    """The main panel legends itself; the significance panel repeats those
    objects, so its legend is opt-in through 'significance.draw_legend'."""

    def test_the_significance_panel_has_no_legend_by_default(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        ax, ax_significance = plot.draw(bump_edge=(3.0, 6.0))
        main = [t.get_text() for t in ax.get_legend().get_texts()]
        assert main == ['Data', 'Reference', 'Bump']
        assert ax_significance.get_legend() is None

    def test_the_significance_legend_is_drawn_when_asked_for(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig,
                              config={'significance.draw_legend': True})
        ax, ax_significance = plot.draw(bump_edge=(3.0, 6.0))
        main = [t.get_text() for t in ax.get_legend().get_texts()]
        panel = [t.get_text()
                 for t in ax_significance.get_legend().get_texts()]
        assert main == ['Data', 'Reference', 'Bump']
        assert panel == ['Significance', 'Bump']

    def test_the_panel_option_scopes_the_global_one(self, hists):
        # the panel's default is a scope of 'draw_legend', not a separate
        # option, so the global entry keeps its own value
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        assert plot.get_target_config('draw_legend', 'significance') is False
        assert plot.get_target_config('draw_legend', None) is True

    def test_the_global_option_turns_both_panels_off(self, hists):
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig,
                              config={'draw_legend': False})
        ax, ax_significance = plot.draw(bump_edge=(3.0, 6.0))
        assert ax.get_legend() is None
        assert ax_significance.get_legend() is None

    def test_the_panel_scope_outranks_the_global_option(self, hists):
        # the scoped entry is the more specific of the two, so a panel
        # legend can be asked for while the main one is turned off
        data, ref, sig = hists
        plot = BumpHunt1DPlot(
            data, ref, sig_hist=sig,
            config={'draw_legend': False, 'significance.draw_legend': True})
        ax, ax_significance = plot.draw(bump_edge=(3.0, 6.0))
        assert ax.get_legend() is None
        assert _legend_texts(ax_significance) == ['Significance', 'Bump']

    def test_the_panel_handles_stay_registered_when_unlabelled(self, hists):
        # the legend is off, not the handles: drawing one on that axis
        # afterwards still finds them
        data, ref, sig = hists
        plot = BumpHunt1DPlot(data, ref, sig_hist=sig)
        _, ax_significance = plot.draw(bump_edge=(3.0, 6.0))
        assert ax_significance.get_legend() is None
        plot.draw_legend(ax_significance)
        assert _legend_texts(ax_significance) == ['Significance', 'Bump']
