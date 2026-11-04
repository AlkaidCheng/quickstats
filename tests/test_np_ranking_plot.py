"""Tests for NPRankingPlot's intake, page rendering and pagination.

NPRankingPlot's only consumer is the run_pulls CLI, which writes files.
These pin the structure of a drawn page (draw(rank_start, rank_end), which
renders one rank range onto the figure), the standard intake (a frame in
the documented schema, or the pulls directory extract_data reads), and the
paging/refusal surface. The assertions are computed from the synthetic
input (pull positions, label text, colors from the class maps) rather than
a stored golden image, so they survive matplotlib version drift while still
catching a change in what is drawn.
"""
import copy
import json

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots.np_ranking_plot import NPRankingPlot
from quickstats.plots.template import NumericFormatter
from tests.helpers import legend_texts


NP_LABELS = ['alpha_A', 'alpha_B', 'alpha_C']
PULL_VALUES = [0.10, -0.30, 0.05]


def _data():
    """Three nuisance parameters with known pulls and impacts, chosen so both
    the correlated and anticorrelated impact branches are exercised. The
    total postfit impacts rank the rows in their given order (A, B, C)."""
    return pd.DataFrame({
        'nuis_label': NP_LABELS,
        'nuis_val':   PULL_VALUES,
        'nuis_up':    [0.90, 0.80, 1.05],
        'nuis_down':  [0.95, 0.85, 0.98],
        'nuis_prefit': [1.0, 1.0, 1.0],
        'impact_postfit_up':   [0.20, -0.15, 0.08],
        'impact_postfit_down': [-0.18, 0.12, -0.07],
        'impact_prefit_up':    [0.25, -0.20, 0.10],
        'impact_prefit_down':  [-0.22, 0.16, -0.09],
    })


def _same_signed_data():
    """The same three nuisance parameters, with the up and down impacts of
    every row sharing a sign so the onesided stacking has something to stack."""
    return _data().assign(
        impact_postfit_up=[0.20, 0.15, 0.08],
        impact_postfit_down=[0.18, 0.12, 0.07],
        impact_prefit_up=[0.25, 0.20, 0.10],
        impact_prefit_down=[0.22, 0.16, 0.09],
    )


def _float_xdata(line):
    try:
        return np.asarray(line.get_xdata(), dtype=float)
    except (TypeError, ValueError):
        return None


def _vertical_line_positions(ax):
    """x of every constant-x line on the axis (the sigma lines)."""
    positions = set()
    for line in ax.lines:
        x = _float_xdata(line)
        if x is not None and x.size >= 2 and np.allclose(x, x[0]):
            positions.add(round(float(x[0]), 6))
    return positions


def _impact_bar_count(ax):
    """Number of impact-bar patches (the BarContainers from ax.bar), which the
    row-shading Rectangles added by draw_hatches do not contribute to."""
    return sum(len(container) for container in ax.containers)


def _shade_patches(ax_impact):
    """The row-shading Rectangles, which are the patches that are not bars."""
    bars = {id(patch) for container in ax_impact.containers for patch in container}
    return [patch for patch in ax_impact.patches if id(patch) not in bars]


def _row_labels(ax_impact):
    """The drawn NP labels, bottom row first (tick order)."""
    return [t.get_text() for t in ax_impact.get_yticklabels() if t.get_text()]


class TestNPRankingRender:
    """The structure of a drawn page: pull axis, impact twin axis, sigma
    lines, NP labels, the registry legend and the analysis label."""

    def test_draw_returns_a_pull_and_an_impact_axis(self):
        plotter = NPRankingPlot(_data())
        ax_pull, ax_impact = plotter.draw()
        assert plotter.figure.get_axes() == [ax_pull, ax_impact]

    def test_pull_markers_sit_at_the_pull_values(self):
        ax_pull, _ = NPRankingPlot(_data()).draw()
        markers = ax_pull.containers[0][0]
        # rank 1 is the top row, so the bottom-first draw order reverses the
        # ranked (= input) order
        assert [float(v) for v in np.asarray(markers.get_xdata())] == PULL_VALUES[::-1]
        assert markers.get_marker() == 'o'
        assert markers.get_color() == 'k'

    def test_nuisance_labels_are_the_impact_axis_ticklabels(self):
        _, ax_impact = NPRankingPlot(_data()).draw()
        # tick order is bottom row first; rank 1 sits at the top
        assert _row_labels(ax_impact) == NP_LABELS[::-1]

    def test_sigma_lines_at_minus_one_zero_and_one(self):
        ax_pull, _ = NPRankingPlot(_data()).draw()
        assert {-1.0, 0.0, 1.0} <= _vertical_line_positions(ax_pull)

    def test_x_range_follows_theta_max(self):
        ax_pull, _ = NPRankingPlot(_data()).draw(theta_max=3)
        assert ax_pull.get_xlim() == (-3.0, 3.0)

    @pytest.mark.parametrize('label, page, texts', [
        pytest.param(False, (), set(), id='no-label-by-default'),
        pytest.param(True, (), {'ATLAS', '  Internal', 'Rank 1 to 3'},
                     id='label-and-rank-range'),
        pytest.param(True, (2, 3), {'ATLAS', '  Internal', 'Rank 2 to 3'},
                     id='the-rank-label-names-the-page'),
    ])
    def test_the_analysis_label_block_is_opt_in(self, label, page, texts):
        """The analysis label appears only once added, and its rank line names
        the page the draw selected."""
        plotter = NPRankingPlot(_data())
        if label:
            plotter.set_analysis_label(collab='ATLAS', status='int')
        ax_pull, _ = plotter.draw(*page)
        assert {t.get_text() for t in ax_pull.texts} == texts

    def test_ranking_label_off_drops_the_rank_range(self):
        """ranking_label=False keeps the analysis label but drops its rank line."""
        plotter = NPRankingPlot(_data(), config={'ranking_label': False})
        plotter.set_analysis_label(collab='ATLAS', status='int')
        ax_pull, _ = plotter.draw()
        assert {t.get_text() for t in ax_pull.texts} == {'ATLAS', '  Internal'}

    def test_each_page_adapts_the_set_label(self):
        """A page's rank line is added to a copy, so the next page names
        only its own range."""
        plotter = NPRankingPlot(_data())
        plotter.set_analysis_label(collab='ATLAS', status='int')
        plotter.draw(1, 2)
        ax_pull, _ = plotter.draw(3, 3)
        assert {t.get_text() for t in ax_pull.texts} == \
               {'ATLAS', '  Internal', 'Rank 3 to 3'}

    def test_a_failed_draw_keeps_the_set_label(self, monkeypatch):
        def fail(ax):
            raise RuntimeError('draw failed')

        plotter = NPRankingPlot(_data())
        plotter.set_analysis_label(collab='ATLAS', extra_text='ggF')
        monkeypatch.setattr(plotter, 'draw_artists', fail)
        with pytest.raises(RuntimeError, match='draw failed'):
            plotter.draw()
        assert plotter.artists['analysis_label'].extra_text == 'ggF'

    @pytest.mark.parametrize('config, bars, visible, entries', [
        pytest.param({}, 12, True,
                     {'Prefit impact (correlated)',
                      'Postfit impact (correlated)'}, id='both'),
        pytest.param({'show_prefit': False}, 6, True,
                     {'Postfit impact (correlated)'}, id='postfit-only'),
        pytest.param({'show_postfit': False}, 6, True,
                     {'Prefit impact (correlated)'}, id='prefit-only'),
        pytest.param({'show_prefit': False, 'show_postfit': False}, 0, False,
                     set(), id='neither'),
    ])
    def test_the_impact_toggles_select_the_bars(self, config, bars, visible,
                                                entries):
        """show_prefit and show_postfit each select their own impact bars,
        legend entry and the visibility of the impact axis."""
        ax_pull, ax_impact = NPRankingPlot(_data(), config=config).draw()
        assert _impact_bar_count(ax_impact) == bars
        assert ax_impact.get_xaxis().get_visible() is visible
        drawn = set(legend_texts(ax_pull))
        assert entries <= drawn
        for absent in ({'Prefit impact (correlated)',
                        'Postfit impact (correlated)'} - entries):
            assert absent not in drawn

    def test_sigma_bands_replace_the_impacts_with_bands(self):
        """sigma_bands draws the one- and two-sigma bands on the pull axis and
        turns the impact bars and the row shading off."""
        ax_pull, ax_impact = NPRankingPlot(
            _data(), config={'sigma_bands': True}).draw()
        assert len(ax_pull.patches) == 2
        assert _impact_bar_count(ax_impact) == 0
        assert _shade_patches(ax_impact) == []

    @pytest.mark.parametrize('shade, patches', [
        pytest.param(True, 2, id='on-by-default'),
        pytest.param(False, 0, id='off'),
    ])
    def test_shade_paints_the_alternating_rows(self, shade, patches):
        """shade paints the alternating row bands behind the impact bars."""
        _, ax_impact = NPRankingPlot(_data(), config={'shade': shade}).draw()
        assert len(_shade_patches(ax_impact)) == patches

    @pytest.mark.parametrize('onesided, heights', [
        pytest.param(True, {0.5}, id='same-signed-impacts-stack-at-half-height'),
        pytest.param(False, {1.0}, id='off-keeps-the-full-height'),
    ])
    def test_onesided_stacks_same_signed_impacts(self, onesided, heights):
        """onesided stacks a row's same-signed impacts at half the row height."""
        _, ax_impact = NPRankingPlot(
            _same_signed_data(), config={'onesided': onesided},
        ).draw(height=1.0, spacing=0.0)
        assert {round(float(p.get_height()), 6)
                for c in ax_impact.containers for p in c} == heights

    def test_legend_lists_the_standard_entries(self):
        ax_pull, _ = NPRankingPlot(_data()).draw()
        texts = set(legend_texts(ax_pull))
        for expected in ('Nuis. Param. Pull', '1 standard deviation',
                         'Prefit impact (correlated)',
                         'Postfit impact (anticorrelated)'):
            assert expected in texts

    def test_sigma_labels_when_correlation_off(self):
        ax_pull, _ = NPRankingPlot(
            _data(), config={'correlation': False}
        ).draw()
        texts = set(legend_texts(ax_pull))
        assert r'Prefit impact ($\theta = \hat{\theta}+\Delta\theta$)' in texts

    def test_show_sigma_false_drops_the_one_sigma_legend_entry(self):
        ax_pull, _ = NPRankingPlot(
            _data(), config={'show_sigma': False}
        ).draw()
        assert '1 standard deviation' not in set(legend_texts(ax_pull))

    def test_default_axis_labels(self):
        ax_pull, ax_impact = NPRankingPlot(_data()).draw()
        assert ax_pull.get_xlabel() == r'$(\hat{\theta}-\theta_0)/\Delta\theta$'
        assert ax_impact.get_xlabel() == r'$\Delta$ $\mu$'

    def test_axis_label_options_land_on_their_axes(self):
        ax_pull, ax_impact = NPRankingPlot(_data()).draw(
            pull_xlabel='pull of NP', impact_xlabel='shift of %(poi)s',
            display_poi='POI',
        )
        assert ax_pull.get_xlabel() == 'pull of NP'
        assert ax_impact.get_xlabel() == 'shift of POI'

    def test_label_map_overrides_the_default_axis_labels(self):
        ax_pull, ax_impact = NPRankingPlot(
            _data(),
            label_map={'pull_xlabel': 'pull',
                       'absolute_impact_xlabel': 'impact of %(poi)s'},
        ).draw()
        assert ax_pull.get_xlabel() == 'pull'
        assert ax_impact.get_xlabel() == r'impact of $\mu$'

    def test_relative_mode_defaults_the_ratio_impact_label(self):
        df = _data()
        df['poi_hat'] = 2.0
        _, ax_impact = NPRankingPlot(df, config={'relative': True}).draw()
        assert ax_impact.get_xlabel() == r'$\Delta$ $\mu$/$\mu$'


class TestNPRankingPaging:
    """draw() renders one page selected as a 1-based inclusive rank range;
    pages tile the ranking without overlap."""

    def test_pages_tile_the_ranking_without_overlap(self):
        import matplotlib.pyplot as plt
        plotter = NPRankingPlot(_data())
        _, ax_impact = plotter.draw(1, 2)
        first = _row_labels(ax_impact)
        plt.close('all')
        _, ax_impact = plotter.draw(3, 4)
        second = _row_labels(ax_impact)
        assert len(first) == 2 and len(second) == 1
        assert not (set(first) & set(second))
        assert set(first + second) == set(NP_LABELS)

    def test_rank_one_is_the_top_row(self):
        # ranked by total postfit impact, alpha_A leads
        _, ax_impact = NPRankingPlot(_data()).draw(1, 1)
        assert _row_labels(ax_impact) == ['alpha_A']

    def test_rank_end_is_clamped_to_the_last_rank(self):
        _, ax_impact = NPRankingPlot(_data()).draw(2, 100)
        assert len(_row_labels(ax_impact)) == 2

    def test_threshold_drops_the_low_impact_tail(self):
        # total postfit impacts: 0.38 (A), 0.27 (B), 0.15 (C)
        _, ax_impact = NPRankingPlot(_data()).draw(threshold=0.2)
        assert _row_labels(ax_impact) == ['alpha_B', 'alpha_A']

    def test_ranking_off_keeps_the_data_order(self):
        _, ax_impact = NPRankingPlot(
            _data(), config={'ranking': False}
        ).draw()
        assert _row_labels(ax_impact) == NP_LABELS[::-1]

    @pytest.mark.parametrize('padding', [7, 3])
    def test_padding_keeps_empty_rows_below_the_plot(self, padding):
        """draw(padding=) reserves that many empty rows below the last row."""
        ax_pull, _ = NPRankingPlot(_data()).draw(padding=padding, height=1.0)
        assert ax_pull.get_ylim() == pytest.approx(
            (-padding, len(NP_LABELS) + 0.5))

    def test_legend_order_names_the_entries_verbatim(self):
        """draw(legend_order=) shows exactly the named entries, in that order."""
        ax_pull, _ = NPRankingPlot(_data()).draw(
            legend_order=['one_sigma', 'pull'])
        assert legend_texts(ax_pull) == ['1 standard deviation',
                                         'Nuis. Param. Pull']

    def test_draw_without_data_raises(self):
        with pytest.raises(ValueError, match='no data'):
            NPRankingPlot().draw()

    @pytest.mark.parametrize('args, match', [
        pytest.param((0,), 'rank_start', id='below-one'),
        pytest.param((4,), 'beyond the last rank', id='beyond-the-last-rank'),
        pytest.param((3, 2), 'rank_end', id='inverted-range'),
    ])
    def test_a_bad_rank_range_raises(self, args, match):
        """A rank range outside the ranking, or inverted, is refused."""
        with pytest.raises(ValueError, match=match):
            NPRankingPlot(_data()).draw(*args)


class TestNPRankingFrameworkResolution:
    """The AbstractPlot resolution paths: user styles/colors/labels/config
    land on the artists, presets translate, and shared state stays clean."""

    @pytest.mark.parametrize('options, read, expected', [
        pytest.param({'styles_map': {'pull': {'errorbar': {'marker': 's'}}}},
                     lambda ax: ax.containers[0][0].get_marker(), 's',
                     id='styles_map'),
        pytest.param({'color_map': {'pull': 'b'}},
                     lambda ax: ax.containers[0][0].get_color(), 'b',
                     id='color_map'),
        pytest.param({'label_map': {'pull': 'Pull override'}},
                     lambda ax: 'Pull override' in set(legend_texts(ax)), True,
                     id='label_map'),
        pytest.param({'config': {'sigma_lines': False}},
                     lambda ax: _vertical_line_positions(ax), set(),
                     id='config'),
    ])
    def test_a_user_override_reaches_the_drawn_page(self, options, read, expected):
        """An entry a caller writes into any of the resolution stores reaches
        the artist it names."""
        ax_pull, _ = NPRankingPlot(_data(), **options).draw()
        assert read(ax_pull) == expected

    def test_user_styles_do_not_collide_with_derived_values(self):
        plotter = NPRankingPlot(
            _data(),
            styles_map={'pull': {'errorbar': {'zorder': 5, 'color': 'g'}}}
        )
        ax_pull, _ = plotter.draw()
        # matplotlib draws the marker line 0.1 above the errorbar zorder
        assert ax_pull.containers[0][0].get_zorder() == pytest.approx(5.1)

    @pytest.mark.parametrize('domain, styled, other', [
        pytest.param('impact_axis', 'impact', 'pull', id='impact-axis'),
        pytest.param('pull_axis', 'pull', 'impact', id='pull-axis'),
    ])
    def test_an_axis_domain_styles_only_its_own_axis(self, domain, styled, other):
        """An axis styling domain reaches its own axis and leaves the other one
        on the base styles."""
        plotter = NPRankingPlot(
            _data(), styles_map={domain: {'xlabel': {'fontsize': 11}}})
        ax_pull, ax_impact = plotter.draw()
        axes = {'pull': ax_pull, 'impact': ax_impact}
        assert axes[styled].xaxis.label.get_fontsize() == 11
        assert axes[other].xaxis.label.get_fontsize() == 18

    def test_the_shared_label_styles_reach_both_axes(self):
        ax_pull, ax_impact = NPRankingPlot(
            _data(), styles={'xlabel': {'fontsize': 11}}).draw()
        assert ax_pull.xaxis.label.get_fontsize() == 11
        assert ax_impact.xaxis.label.get_fontsize() == 11

    def test_the_linebreak_config_wraps_the_axis_labels(self):
        ax_pull, ax_impact = NPRankingPlot(
            _data(), config={'xlabellinebreak': 12}).draw(
            pull_xlabel='pull of the nuisance parameter',
            impact_xlabel='impact on the parameter of interest')
        assert ax_pull.get_xlabel() == 'pull of the\nnuisance\nparameter'
        assert ax_impact.get_xlabel() == 'impact on\nthe\nparameter of\ninterest'

    def test_the_grid_config_draws_the_grid_on_both_axes(self):
        ax_pull, ax_impact = NPRankingPlot(_data(), config={'draw_grid': True}).draw()
        for ax in (ax_pull, ax_impact):
            gridlines = ax.xaxis.get_gridlines()
            assert gridlines and all(line.get_visible() for line in gridlines)

    @pytest.mark.parametrize('domain, styled, other', [
        pytest.param('impact_axis', 'impact', 'pull', id='impact-axis'),
        pytest.param('pull_axis', 'pull', 'impact', id='pull-axis'),
    ])
    def test_an_axis_domain_tick_format_reaches_only_its_own_axis(
            self, domain, styled, other):
        """The tick formatter of the ``xtick`` styles entry resolves per
        axis domain like the other axis-side entries."""
        ax_pull, ax_impact = NPRankingPlot(
            _data(), styles_map={domain: {'xtick': {'format': 'numeric'}}}).draw()
        axes = {'pull': ax_pull, 'impact': ax_impact}
        assert isinstance(axes[styled].xaxis.get_major_formatter(), NumericFormatter)
        assert not isinstance(axes[other].xaxis.get_major_formatter(), NumericFormatter)

    def test_set_analysis_label_accepts_a_preset_name(self):
        plotter = NPRankingPlot(_data())
        plotter.set_analysis_label('atlas_run2')
        assert plotter.has_artist('analysis_label')
        ax_pull, _ = plotter.draw()
        assert any('13 TeV' in t.get_text() for t in ax_pull.texts)

    def test_shade_zorder_override_does_not_collide(self):
        plotter = NPRankingPlot(_data(), styles={'shade': {'zorder': 0}})
        _, ax_impact = plotter.draw()
        bar_patches = {id(p) for c in ax_impact.containers for p in c}
        shade_zorders = {p.get_zorder() for p in ax_impact.patches
                         if id(p) not in bar_patches}
        assert shade_zorders == {0}

    def test_trex_template_recolors_the_postfit_bars(self):
        _, ax_impact = NPRankingPlot(_data(), template='trex').draw()
        facecolors = {
            patch.get_facecolor()
            for container in ax_impact.containers for patch in container
        }
        assert matplotlib.colors.to_rgba('#00FFFF', alpha=0.6) in facecolors
        # the merge keeps the untouched entries: prefit bars stay outline-only
        assert any(not patch.get_fill()
                   for container in ax_impact.containers for patch in container)

    def test_repeated_draws_leave_class_state_untouched(self):
        snapshot = {
            name: copy.deepcopy(getattr(NPRankingPlot, name))
            for name in ('STYLES', 'STYLES_MAP', 'COLOR_MAP', 'LABEL_MAP',
                         'CONFIG', 'TEMPLATES')
        }
        plotter = NPRankingPlot(
            _data(),
            styles_map={'pull': {'errorbar': {'marker': 's'}}},
            color_map={'one_sigma': 'm'},
        )
        plotter.draw()
        plotter.draw(theta_max=3)
        for name, expected in snapshot.items():
            assert getattr(NPRankingPlot, name) == expected

    @pytest.mark.parametrize('options, kwargs, written, absent', [
        pytest.param({}, {}, ['test_rank_0001_to_0003.pdf'], ('png', 'eps'),
                     id='one-combined-pdf-by-default'),
        pytest.param({}, {'formats': {'png'}},
                     ['test_rank_0001_to_0002.png',
                      'test_rank_0003_to_0003.png'], ('pdf',),
                     id='the-requested-format-per-page'),
        pytest.param({'combine_pdf': False}, {},
                     ['test_rank_0001_to_0002.pdf',
                      'test_rank_0003_to_0003.pdf'], ('png',),
                     id='combine_pdf-off-writes-one-pdf-per-page'),
        pytest.param({'output_basename': '{outname}_page{rank_start}'},
                     {'formats': {'png'}},
                     ['test_page1.png', 'test_page3.png'], ('pdf',),
                     id='output_basename-names-the-files'),
    ])
    def test_plot_writes_the_configured_files(self, tmp_path, options, kwargs,
                                              written, absent):
        """The output policy names the files plot() leaves in the directory."""
        plotter = NPRankingPlot(data=_data(), config=options)
        plotter.plot(rank_per_plot=2, outdir=str(tmp_path), outname='test',
                     **kwargs)
        assert sorted(p.name for p in tmp_path.iterdir()) == written
        for suffix in absent:
            assert not list(tmp_path.glob(f'*.{suffix}'))

    @pytest.mark.parametrize('kwargs, pages', [
        pytest.param({'n_rank': 2}, ['test_rank_0001_to_0001.png',
                                     'test_rank_0002_to_0002.png'],
                     id='n_rank-caps-the-ranking'),
        pytest.param({'threshold': 0.2}, ['test_rank_0001_to_0001.png',
                                          'test_rank_0002_to_0002.png'],
                     id='threshold-drops-the-low-impact-tail'),
    ])
    def test_plot_narrows_the_ranking(self, tmp_path, kwargs, pages):
        """plot(n_rank=) and plot(threshold=) narrow the ranking before it is
        cut into pages."""
        NPRankingPlot(data=_data()).plot(
            rank_per_plot=1, outdir=str(tmp_path), outname='test',
            formats={'png'}, **kwargs)
        assert sorted(p.name for p in tmp_path.glob('*.png')) == pages

    @pytest.mark.parametrize('fix_axis_scale, shared', [
        pytest.param(True, True, id='pages-share-the-impact-range'),
        pytest.param(False, False, id='off-lets-each-page-scale-itself'),
    ])
    def test_fix_axis_scale_shares_the_impact_range(self, tmp_path,
                                                    fix_axis_scale, shared):
        """fix_axis_scale gives every page the same impact x range."""
        pages = NPRankingPlot(
            data=_data(), config={'fix_axis_scale': fix_axis_scale},
        ).plot(rank_per_plot=2, outdir=str(tmp_path), outname='test',
               formats={'png'})
        ranges = [tuple(page[1].get_xlim()) for page in pages]
        assert (ranges[0] == ranges[1]) is shared


class TestNPRankingDefectFixes:
    """The guards on degenerate geometry and data: a non-unit row height,
    relative impacts with a degenerate POI, and an empty ranking claiming
    a saved file."""

    @pytest.mark.parametrize('height', [0.8, 0.7, 1.5])
    def test_non_unit_height_scales_the_row_grid(self, height):
        padding = 7
        ax_pull, _ = NPRankingPlot(_data()).draw(height=height, padding=padding)
        markers = ax_pull.containers[0][0]
        y = np.asarray(markers.get_ydata(), dtype=float)
        assert np.allclose(y, np.arange(len(NP_LABELS)) * height)
        n = len(NP_LABELS)
        assert ax_pull.get_ylim() == pytest.approx(
            (-padding * height, n * height + height / 2)
        )

    def test_non_unit_height_shade_rows_match_the_row_height(self):
        height = 0.8
        _, ax_impact = NPRankingPlot(_data()).draw(height=height)
        bar_patches = {id(p) for c in ax_impact.containers for p in c}
        shade_heights = {round(p.get_height(), 6) for p in ax_impact.patches
                         if id(p) not in bar_patches}
        assert shade_heights == {height}

    def test_relative_impacts_scale_by_poi_hat(self):
        df = _data()
        df['poi_hat'] = 2.0
        absolute = NPRankingPlot(df).draw()
        widths_abs = sorted(p.get_width() for c in absolute[1].containers for p in c)
        import matplotlib.pyplot as plt
        plt.close('all')
        relative = NPRankingPlot(df, config={'relative': True}).draw()
        widths_rel = sorted(p.get_width() for c in relative[1].containers for p in c)
        assert np.allclose(widths_rel, np.asarray(widths_abs) / 2.0)

    @pytest.mark.parametrize('poi_hat', [
        pytest.param(0.0, id='zero'),
        pytest.param([2.0, float('nan'), 2.0], id='nan'),
        pytest.param(None, id='column-absent'),
    ])
    def test_a_degenerate_poi_hat_raises(self, poi_hat):
        """Relative impacts need a fitted POI to divide by."""
        df = _data()
        if poi_hat is not None:
            df['poi_hat'] = poi_hat
        with pytest.raises(ValueError, match='poi_hat'):
            NPRankingPlot(df, config={'relative': True}).draw()

    @pytest.mark.parametrize('kwargs, match', [
        pytest.param({'height': 0.0}, 'height', id='zero-height'),
        pytest.param({'height': -1.0}, 'height', id='negative-height'),
        pytest.param({'height': 1.0, 'spacing': 1.5}, 'spacing',
                     id='spacing-above-the-row-height'),
        pytest.param({'height': 1.0, 'spacing': 1.0}, 'spacing',
                     id='spacing-equal-to-the-row-height'),
        pytest.param({'spacing': -0.1}, 'spacing', id='negative-spacing'),
    ])
    def test_a_bad_row_geometry_raises(self, kwargs, match):
        """A row height or spacing that would collapse or invert the impact
        bars (their height is height - spacing) is refused."""
        with pytest.raises(ValueError, match=match):
            NPRankingPlot(_data()).draw(**kwargs)

    def test_valid_spacing_thins_the_bars(self):
        _, ax_impact = NPRankingPlot(_data()).draw(height=1.0, spacing=0.4)
        bar_heights = {round(p.get_height(), 6)
                       for c in ax_impact.containers for p in c}
        assert bar_heights <= {0.6, 0.3}  # full bars, halved when onesided

    def test_empty_ranking_writes_nothing(self, tmp_path):
        outdir = tmp_path / 'ranking'
        plotter = NPRankingPlot(data=_data().iloc[0:0])
        assert plotter.plot(outdir=str(outdir), outname='test') == []
        assert not outdir.exists()


class TestNPRankingPlotReturn:
    """plot() returns one (pull, impact) axes pair per page and detaches the
    saved pages from the pyplot registry; the returned axes keep every page
    alive and usable."""

    def test_one_axes_pair_per_page(self, tmp_path):
        pages = NPRankingPlot(data=_data()).plot(
            rank_per_plot=2, outdir=str(tmp_path), outname='test')
        assert len(pages) == 2
        first_rows = _row_labels(pages[0][1])
        second_rows = _row_labels(pages[1][1])
        assert len(first_rows) == 2 and len(second_rows) == 1
        assert not (set(first_rows) & set(second_rows))
        assert set(first_rows + second_rows) == set(NP_LABELS)

    def test_pages_leave_the_pyplot_registry(self, tmp_path):
        import matplotlib.pyplot as plt
        plt.close('all')
        NPRankingPlot(data=_data()).plot(
            rank_per_plot=2, outdir=str(tmp_path), outname='test')
        assert plt.get_fignums() == []

    def test_a_returned_page_stays_usable(self, tmp_path):
        pages = NPRankingPlot(data=_data()).plot(
            rank_per_plot=2, outdir=str(tmp_path), outname='test')
        ax_pull, _ = pages[0]
        target = tmp_path / 'page1_again.png'
        ax_pull.figure.savefig(str(target))
        assert target.exists()


class TestPullResultIntake:
    """The standard intake: a frame in the documented schema, or the pulls
    directory extract_data reads into it; malformed inputs are refused and
    leave the plot pristine."""

    @staticmethod
    def _pull_files(directory):
        for index, label in enumerate(NP_LABELS):
            payload = {
                'nuis': {
                    'name': label,
                    'theta_hat': 0.1 * index,
                    'theta_0': 0.0,
                    'theta_errhi': 0.5,
                    'theta_errlo': -0.5,
                    'theta_errprefit': 1.0,
                },
                'fit_status': {
                    'uncond_fit': 0,
                    'sigma_up_postfit': 0, 'sigma_down_postfit': 0,
                    'sigma_up_prefit': 0, 'sigma_down_prefit': 0,
                },
                'poi': {
                    'name': 'mu',
                    'mu_hat': 1.0,
                    'up': 0.2, 'down': -0.2,
                    'up_nom': 0.3, 'down_nom': -0.3,
                },
            }
            (directory / f'{label}.json').write_text(json.dumps(payload))

    @pytest.mark.parametrize('read', [
        pytest.param(lambda path: NPRankingPlot(data=path, poi='mu').data,
                     id='through-the-constructor'),
        pytest.param(
            lambda path: (lambda p: (p.load_data(path, poi='mu'), p.data)[1])(
                NPRankingPlot()),
            id='through-load_data'),
        pytest.param(lambda path: NPRankingPlot.extract_data(path, poi='mu'),
                     id='through-extract_data'),
    ])
    def test_a_pulls_directory_is_read_into_the_standard_frame(self, tmp_path, read):
        """A directory of pull result files reads into the documented schema,
        whichever intake the caller uses."""
        self._pull_files(tmp_path)
        frame = read(str(tmp_path))
        assert sorted(frame['nuis_label']) == sorted(NP_LABELS)
        assert 'impact_postfit_up' in frame.columns
        assert 'impact_postfit_total' in frame.columns

    def test_extract_data_without_a_poi_reads_the_pull_columns_only(self, tmp_path):
        """Without a POI to take impacts against, the frame carries the pull
        columns and nothing else."""
        self._pull_files(tmp_path)
        frame = NPRankingPlot.extract_data(str(tmp_path))
        assert sorted(frame.columns) == sorted(NPRankingPlot.REQUIRED_COLUMNS)

    @pytest.mark.parametrize('build, exception, match', [
        pytest.param(lambda path: NPRankingPlot(data=str(path)), ValueError,
                     'no pull result files', id='empty-directory'),
        pytest.param(lambda path: NPRankingPlot(data=str(path / 'nowhere')),
                     FileNotFoundError, 'nowhere', id='missing-directory'),
        pytest.param(
            lambda path: ((path / 'other.json').write_text('{"unrelated": 1}'),
                          NPRankingPlot(data=str(path)))[1],
            ValueError, 'not a pull result file', id='a-json-that-is-not-a-pull'),
        pytest.param(
            lambda path: NPRankingPlot(data=pd.DataFrame({'nuis_label': ['a']})),
            ValueError, 'missing the column', id='frame-missing-the-schema'),
    ])
    def test_a_bad_pull_input_is_refused(self, tmp_path, build, exception, match):
        """An intake that cannot yield the documented schema is refused."""
        with pytest.raises(exception, match=match):
            build(tmp_path)

    def test_missing_impact_totals_are_derived(self):
        plotter = NPRankingPlot(data=_data())
        totals = plotter.data['impact_postfit_total']
        assert np.allclose(totals, [0.38, 0.27, 0.15])

    def test_the_caller_frame_is_not_mutated(self):
        frame = _data()
        NPRankingPlot(data=frame)
        assert 'impact_postfit_total' not in frame.columns


class TestPageGeometry:
    """The page layout: every page shares the configured row pitch in
    inches, the margins fit the NP names and the axis labels, and a save
    reproduces the live figure without cropping."""

    @staticmethod
    def _frame(n, label='alpha_Sys_{i:02d}'):
        return pd.DataFrame({
            'nuis_label': [label.format(i=i) for i in range(n)],
            'nuis_val': np.linspace(-0.5, 0.5, n),
            'nuis_up': np.full(n, 0.9),
            'nuis_down': np.full(n, 0.95),
            'nuis_prefit': np.ones(n),
            'impact_postfit_up': np.linspace(0.30, 0.05, n),
            'impact_postfit_down': -np.linspace(0.28, 0.04, n),
            'impact_prefit_up': np.linspace(0.35, 0.06, n),
            'impact_prefit_down': -np.linspace(0.30, 0.05, n),
        })

    @staticmethod
    def _row_pitch(ax, n_rows, padding=7):
        fig_height = ax.figure.get_size_inches()[1]
        return (ax.get_position().height * fig_height
                / (n_rows + padding + 0.5))

    @staticmethod
    def _axes_inches(ax):
        return ax.get_position().width * ax.figure.get_size_inches()[0]

    @pytest.mark.parametrize('config, n_rows, pitch', [
        pytest.param({}, 20, 0.4, id='default-many-rows'),
        pytest.param({}, 3, 0.4, id='default-few-rows'),
        pytest.param({'row_height': 0.6}, 10, 0.6, id='an-explicit-override'),
    ])
    def test_the_row_pitch_follows_the_row_height_config(self, config, n_rows,
                                                         pitch):
        """Every page gives a row the configured height in inches, whatever the
        number of rows it holds."""
        ax_pull, _ = NPRankingPlot(self._frame(n_rows), config=config).draw()
        assert self._row_pitch(ax_pull, n_rows) == pytest.approx(pitch, abs=1e-6)

    def test_auto_row_height_tracks_the_label_height(self):
        from quickstats.plots.layout import AxesLayout
        plotter = NPRankingPlot(
            self._frame(10), config={'row_height': 'auto'}
        )
        ax_pull, _ = plotter.draw()
        label_height = AxesLayout(ax_pull).sizes(
            ax_pull.get_yticklabels())[:, 1].max()
        assert self._row_pitch(ax_pull, 10) == pytest.approx(
            label_height * 1.2, abs=1e-6)

    def test_row_height_none_keeps_the_figure_height(self):
        plotter = NPRankingPlot(self._frame(10), config={
            'row_height': None, 'autofit_labels': False,
        })
        ax_pull, _ = plotter.draw()
        seed = plotter.get_target_styles('figure')['figsize']
        assert ax_pull.figure.get_size_inches()[1] == pytest.approx(
            seed[1], abs=1e-6)

    def test_an_unknown_row_height_string_is_refused(self):
        plotter = NPRankingPlot(
            self._frame(3), config={'row_height': 'huge'}
        )
        with pytest.raises(ValueError, match='row_height'):
            plotter.draw()

    def test_long_names_stay_inside_the_live_figure(self):
        from quickstats.plots.layout import AxesLayout
        frame = self._frame(5, label='alpha_' + 'VeryLong' * 12 + '_{i}')
        ax_pull, _ = NPRankingPlot(frame).draw()
        boxes = AxesLayout(ax_pull).extents(ax_pull.get_yticklabels())
        assert boxes[:, 0].min() >= 0
        # wider than the margin cap allows, so the figure grew leftward
        assert ax_pull.figure.get_size_inches()[0] > 8

    def test_axis_labels_stay_inside_the_live_figure(self):
        from quickstats.plots.layout import AxesLayout
        ax_pull, ax_impact = NPRankingPlot(self._frame(5)).draw()
        figure = ax_pull.figure
        height = figure.get_size_inches()[1]
        bottom = AxesLayout(ax_pull).extents(
            [ax_pull.xaxis.label, *ax_pull.get_xticklabels()])
        top = AxesLayout(ax_pull).extents([ax_impact.xaxis.label])
        assert bottom[:, 1].min() >= 0
        assert top[:, 3].max() <= height

    def test_autosize_off_keeps_the_seed_margins(self):
        frame = self._frame(5, label='alpha_' + 'VeryLong' * 12 + '_{i}')
        plotter = NPRankingPlot(frame, config={
            'autosize_row_labels': False, 'autofit_labels': False,
        })
        ax_pull, _ = plotter.draw()
        assert ax_pull.figure.get_size_inches()[0] == pytest.approx(8.0)

    def test_the_row_label_cap_bounds_what_the_margin_takes_from_the_axes(self):
        """row_label_max_width is the fraction of the figure width the row-name
        margin may claim from the plotting area; a cap of 0 claims none of it,
        so the whole margin comes from a wider figure."""
        frame = self._frame(5, label='alpha_' + 'VeryLong' * 12 + '_{i}')

        def figure_width(cap):
            ax_pull, _ = NPRankingPlot(
                frame, config={'row_label_max_width': cap}).draw()
            return ax_pull.figure.get_size_inches()[0]

        assert figure_width(0.0) > figure_width(0.3)

    @pytest.mark.parametrize('config, match', [
        pytest.param({'row_label_max_width': 1.5}, 'between 0 and 1',
                     id='cap-above-one'),
        pytest.param({'row_label_max_width': -0.2}, 'between 0 and 1',
                     id='cap-negative'),
        pytest.param({'min_axes_width': -1.0},
                     "'min_axes_width' must be a positive",
                     id='floor-negative'),
    ])
    def test_a_margin_setting_outside_its_range_is_refused(self, config,
                                                           match):
        """The cap is a fraction of the figure width and the floor a number
        of inches of axes; a value outside that is refused at draw."""
        with pytest.raises(ValueError, match=match):
            NPRankingPlot(self._frame(3), config=config).draw()

    def test_min_axes_width_floors_the_plotting_area(self):
        """min_axes_width floors the plotting area in inches, the figure
        widening to absorb the row-name margin."""
        frame = self._frame(5, label='alpha_' + 'VeryLong' * 12 + '_{i}')

        def axes_inches(min_axes_width):
            ax_pull, _ = NPRankingPlot(frame, config={
                'row_label_max_width': 0.3,
                'min_axes_width': min_axes_width}).draw()
            return self._axes_inches(ax_pull)

        assert axes_inches(1.0) < 6.0
        assert axes_inches(6.0) == pytest.approx(6.0, abs=0.01)

    def test_a_saved_page_reproduces_the_live_figure(self, tmp_path):
        plotter = NPRankingPlot(self._frame(25))
        pages = plotter.plot(
            formats='png', rank_per_plot=20, outdir=str(tmp_path)
        )
        from PIL import Image
        saved = sorted(tmp_path.glob('*.png'))
        assert len(saved) == len(pages) == 2
        for path, (ax_pull, _) in zip(saved, pages):
            figure = ax_pull.figure
            expected = tuple(
                round(side * figure.dpi)
                for side in figure.get_size_inches()
            )
            assert Image.open(path).size == expected
