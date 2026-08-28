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


def _legend_texts(ax):
    legend = ax.get_legend()
    if legend is None:
        return set()
    return {text.get_text() for text in legend.get_texts()}


def _row_labels(ax_impact):
    """The drawn NP labels, bottom row first (tick order)."""
    return [t.get_text() for t in ax_impact.get_yticklabels() if t.get_text()]


class TestNPRankingRender:
    """The structure of a drawn page: pull axis, impact twin axis, sigma
    lines, NP labels, the registry legend and the analysis label."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        import matplotlib.pyplot as plt
        yield
        plt.close('all')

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

    def test_impact_bars_are_drawn_on_the_twin_axis(self):
        _, ax_impact = NPRankingPlot(_data()).draw()
        assert _impact_bar_count(ax_impact) > 0

    def test_sigma_lines_at_minus_one_zero_and_one(self):
        ax_pull, _ = NPRankingPlot(_data()).draw()
        assert {-1.0, 0.0, 1.0} <= _vertical_line_positions(ax_pull)

    def test_x_range_follows_theta_max(self):
        ax_pull, _ = NPRankingPlot(_data()).draw(theta_max=3)
        assert ax_pull.get_xlim() == (-3.0, 3.0)

    def test_no_analysis_label_by_default(self):
        ax_pull, _ = NPRankingPlot(_data()).draw()
        assert not ax_pull.texts

    def test_analysis_and_rank_labels_drawn_when_configured(self):
        plotter = NPRankingPlot(_data())
        plotter.add_analysis_label(collab='ATLAS', status='int')
        ax_pull, _ = plotter.draw()
        texts = {t.get_text() for t in ax_pull.texts}
        assert 'ATLAS' in texts
        assert 'Rank 1 to 3' in texts

    def test_legend_lists_the_standard_entries(self):
        ax_pull, _ = NPRankingPlot(_data()).draw()
        texts = _legend_texts(ax_pull)
        for expected in ('Nuis. Param. Pull', '1 standard deviation',
                         'Prefit impact (correlated)',
                         'Postfit impact (anticorrelated)'):
            assert expected in texts

    def test_sigma_labels_when_correlation_off(self):
        ax_pull, _ = NPRankingPlot(
            _data(), config={'correlation': False}
        ).draw()
        texts = _legend_texts(ax_pull)
        assert r'Prefit impact ($\theta = \hat{\theta}+\Delta\theta$)' in texts

    def test_show_sigma_false_drops_the_one_sigma_legend_entry(self):
        ax_pull, _ = NPRankingPlot(
            _data(), config={'show_sigma': False}
        ).draw()
        assert '1 standard deviation' not in _legend_texts(ax_pull)

    def test_no_impact_hides_the_impact_axis_and_bars(self):
        plotter = NPRankingPlot(
            _data(), config={'show_prefit': False, 'show_postfit': False}
        )
        ax_pull, ax_impact = plotter.draw()
        assert ax_impact.get_xaxis().get_visible() is False
        assert _impact_bar_count(ax_impact) == 0
        assert 'Prefit impact (correlated)' not in _legend_texts(ax_pull)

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

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        import matplotlib.pyplot as plt
        yield
        plt.close('all')

    def test_default_range_draws_every_row(self):
        _, ax_impact = NPRankingPlot(_data()).draw()
        assert len(_row_labels(ax_impact)) == len(NP_LABELS)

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

    def test_the_rank_label_names_the_page_range(self):
        plotter = NPRankingPlot(_data())
        plotter.add_analysis_label(collab='ATLAS', status='int')
        ax_pull, _ = plotter.draw(2, 3)
        assert 'Rank 2 to 3' in {t.get_text() for t in ax_pull.texts}

    def test_threshold_drops_the_low_impact_tail(self):
        # total postfit impacts: 0.38 (A), 0.27 (B), 0.15 (C)
        _, ax_impact = NPRankingPlot(_data()).draw(threshold=0.2)
        assert _row_labels(ax_impact) == ['alpha_B', 'alpha_A']

    def test_ranking_off_keeps_the_data_order(self):
        _, ax_impact = NPRankingPlot(
            _data(), config={'ranking': False}
        ).draw()
        assert _row_labels(ax_impact) == NP_LABELS[::-1]

    def test_draw_without_data_raises(self):
        with pytest.raises(ValueError, match='no data'):
            NPRankingPlot().draw()

    def test_rank_start_below_one_raises(self):
        with pytest.raises(ValueError, match='rank_start'):
            NPRankingPlot(_data()).draw(0)

    def test_rank_start_beyond_the_last_rank_raises(self):
        with pytest.raises(ValueError, match='beyond the last rank'):
            NPRankingPlot(_data()).draw(4)

    def test_inverted_rank_range_raises(self):
        with pytest.raises(ValueError, match='rank_end'):
            NPRankingPlot(_data()).draw(3, 2)


class TestNPRankingFrameworkResolution:
    """The AbstractPlot resolution paths: user styles/colors/labels/config
    land on the artists, presets translate, and shared state stays clean."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        import matplotlib.pyplot as plt
        yield
        plt.close('all')

    def test_styles_map_override_lands_on_the_artist(self):
        plotter = NPRankingPlot(
            _data(), styles_map={'pull': {'errorbar': {'marker': 's'}}}
        )
        ax_pull, _ = plotter.draw()
        assert ax_pull.containers[0][0].get_marker() == 's'

    def test_color_map_override_lands_on_the_artist(self):
        plotter = NPRankingPlot(_data(), color_map={'pull': 'b'})
        ax_pull, _ = plotter.draw()
        assert ax_pull.containers[0][0].get_color() == 'b'

    def test_label_map_override_lands_in_the_legend(self):
        plotter = NPRankingPlot(_data(), label_map={'pull': 'Pull override'})
        ax_pull, _ = plotter.draw()
        assert 'Pull override' in _legend_texts(ax_pull)

    def test_config_override_drops_the_sigma_lines(self):
        plotter = NPRankingPlot(_data(), config={'sigma_lines': False})
        ax_pull, _ = plotter.draw()
        assert not _vertical_line_positions(ax_pull)

    def test_user_styles_do_not_collide_with_derived_values(self):
        plotter = NPRankingPlot(
            _data(),
            styles_map={'pull': {'errorbar': {'zorder': 5, 'color': 'g'}}}
        )
        ax_pull, _ = plotter.draw()
        # matplotlib draws the marker line 0.1 above the errorbar zorder
        assert ax_pull.containers[0][0].get_zorder() == pytest.approx(5.1)

    def test_axis_domains_style_their_own_axis(self):
        plotter = NPRankingPlot(
            _data(),
            styles_map={'impact_axis': {'xlabel': {'fontsize': 11}}},
        )
        ax_pull, ax_impact = plotter.draw()
        assert ax_impact.xaxis.label.get_fontsize() == 11
        # the pull axis keeps the base xlabel styles
        assert ax_pull.xaxis.label.get_fontsize() == 18

    def test_pull_axis_domain_styles_the_bottom_axis(self):
        plotter = NPRankingPlot(
            _data(),
            styles_map={'pull_axis': {'xlabel': {'fontsize': 11}}},
        )
        ax_pull, ax_impact = plotter.draw()
        assert ax_pull.xaxis.label.get_fontsize() == 11
        assert ax_impact.xaxis.label.get_fontsize() == 18

    def test_add_analysis_label_accepts_a_preset_name(self):
        plotter = NPRankingPlot(_data())
        plotter.add_analysis_label('atlas_run2')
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

    def test_non_mapping_template_yaml_is_rejected(self, tmp_path):
        template_file = tmp_path / 'template.yaml'
        template_file.write_text('- styles\n- config\n')
        with pytest.raises(ValueError, match='must be a mapping'):
            NPRankingPlot(template=str(template_file))

    def test_trex_template_recolors_the_postfit_bars(self):
        _, ax_impact = NPRankingPlot(_data(), template='trex').draw()
        facecolors = {
            patch.get_facecolor()
            for container in ax_impact.containers for patch in container
        }
        assert matplotlib.colors.to_rgba('#00FFFF', alpha=0.6) in facecolors

    def test_use_template_applies_to_a_built_instance(self):
        plotter = NPRankingPlot(_data())
        plotter.use_template('trex')
        _, ax_impact = plotter.draw()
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

    def test_plot_defaults_to_a_single_combined_pdf(self, tmp_path):
        plotter = NPRankingPlot(data=_data())
        plotter.plot(rank_per_plot=2, outdir=str(tmp_path), outname='test')
        assert [p.name for p in tmp_path.glob('*.pdf')] == ['test_rank_0001_to_0003.pdf']
        assert not list(tmp_path.glob('*.png'))
        assert not list(tmp_path.glob('*.eps'))

    def test_plot_writes_the_requested_formats(self, tmp_path):
        plotter = NPRankingPlot(data=_data())
        plotter.plot(rank_per_plot=2, outdir=str(tmp_path), outname='test',
                     formats={'png'})
        pngs = sorted(p.name for p in tmp_path.glob('*.png'))
        assert pngs == ['test_rank_0001_to_0002.png', 'test_rank_0003_to_0003.png']
        assert not list(tmp_path.glob('*.pdf'))

    def test_output_basename_config_names_the_files(self, tmp_path):
        plotter = NPRankingPlot(
            data=_data(),
            config={'output_basename': '{outname}_page{rank_start}'})
        plotter.plot(rank_per_plot=2, outdir=str(tmp_path), outname='rk',
                     formats={'png'})
        pngs = sorted(p.name for p in tmp_path.glob('*.png'))
        assert pngs == ['rk_page1.png', 'rk_page3.png']


class TestNPRankingDefectFixes:
    """The guards on degenerate geometry and data: a non-unit row height,
    relative impacts with a degenerate POI, and an empty ranking claiming
    a saved file."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        import matplotlib.pyplot as plt
        yield
        plt.close('all')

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

    def test_relative_with_zero_poi_hat_raises(self):
        df = _data()
        df['poi_hat'] = 0.0
        with pytest.raises(ValueError, match='poi_hat'):
            NPRankingPlot(df, config={'relative': True}).draw()

    def test_relative_with_nan_poi_hat_raises(self):
        df = _data()
        df['poi_hat'] = [2.0, float('nan'), 2.0]
        with pytest.raises(ValueError, match='poi_hat'):
            NPRankingPlot(df, config={'relative': True}).draw()

    def test_non_positive_height_raises(self):
        with pytest.raises(ValueError, match='height'):
            NPRankingPlot(_data()).draw(height=0.0)
        with pytest.raises(ValueError, match='height'):
            NPRankingPlot(_data()).draw(height=-1.0)

    def test_spacing_reaching_the_row_height_raises(self):
        """A spacing at or above the row height would invert the impact
        bars (their height is height - spacing)."""
        with pytest.raises(ValueError, match='spacing'):
            NPRankingPlot(_data()).draw(height=1.0, spacing=1.5)
        with pytest.raises(ValueError, match='spacing'):
            NPRankingPlot(_data()).draw(height=1.0, spacing=1.0)
        with pytest.raises(ValueError, match='spacing'):
            NPRankingPlot(_data()).draw(spacing=-0.1)

    def test_valid_spacing_thins_the_bars(self):
        _, ax_impact = NPRankingPlot(_data()).draw(height=1.0, spacing=0.4)
        bar_heights = {round(p.get_height(), 6)
                       for c in ax_impact.containers for p in c}
        assert bar_heights <= {0.6, 0.3}  # full bars, halved when onesided

    def test_relative_without_poi_hat_column_raises(self):
        with pytest.raises(ValueError, match='poi_hat'):
            NPRankingPlot(_data(), config={'relative': True}).draw()

    def test_empty_ranking_writes_nothing(self, tmp_path):
        outdir = tmp_path / 'ranking'
        plotter = NPRankingPlot(data=_data().iloc[0:0])
        assert plotter.plot(outdir=str(outdir), outname='test') == []
        assert not outdir.exists()


class TestNPRankingPlotReturn:
    """plot() returns one (pull, impact) axes pair per page and detaches the
    saved pages from the pyplot registry; the returned axes keep every page
    alive and usable."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        import matplotlib.pyplot as plt
        yield
        plt.close('all')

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

    def test_a_frame_loads_directly(self):
        plotter = NPRankingPlot(data=_data())
        assert list(plotter.data['nuis_label']) == list(NP_LABELS)

    def test_a_directory_is_read_into_the_frame(self, tmp_path):
        self._pull_files(tmp_path)
        plotter = NPRankingPlot(data=str(tmp_path), poi='mu')
        assert sorted(plotter.data['nuis_label']) == sorted(NP_LABELS)
        assert 'impact_postfit_up' in plotter.data.columns

    def test_a_directory_loads_after_construction(self, tmp_path):
        self._pull_files(tmp_path)
        plotter = NPRankingPlot()
        assert plotter.data is None
        plotter.load_data(str(tmp_path), poi='mu')
        assert sorted(plotter.data['nuis_label']) == sorted(NP_LABELS)

    def test_no_data_loads_nothing(self):
        assert NPRankingPlot().data is None

    def test_extract_data_reads_the_standard_frame(self, tmp_path):
        self._pull_files(tmp_path)
        df = NPRankingPlot.extract_data(str(tmp_path), poi='mu')
        assert sorted(df['nuis_label']) == sorted(NP_LABELS)
        assert 'impact_postfit_total' in df.columns

    def test_an_empty_directory_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match='no pull result files'):
            NPRankingPlot(data=str(tmp_path))

    def test_a_missing_directory_is_refused(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            NPRankingPlot(data=str(tmp_path / 'nowhere'))

    def test_a_non_pull_json_file_is_refused(self, tmp_path):
        (tmp_path / 'other.json').write_text('{"unrelated": 1}')
        with pytest.raises(ValueError, match='not a pull result file'):
            NPRankingPlot(data=str(tmp_path))

    def test_a_frame_missing_the_schema_columns_is_refused(self):
        with pytest.raises(ValueError, match='missing the column'):
            NPRankingPlot(data=pd.DataFrame({'nuis_label': ['a']}))

    def test_a_rejected_frame_leaves_the_loaded_data(self, tmp_path):
        plotter = NPRankingPlot(data=_data())
        with pytest.raises(ValueError):
            plotter.load_data(pd.DataFrame({'nuis_label': ['a']}))
        assert list(plotter.data['nuis_label']) == list(NP_LABELS)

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

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        import matplotlib.pyplot as plt
        yield
        plt.close('all')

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

    def test_pages_share_the_configured_row_pitch(self):
        for n_rows in (20, 3):
            ax_pull, _ = NPRankingPlot(self._frame(n_rows)).draw()
            assert self._row_pitch(ax_pull, n_rows) == pytest.approx(
                0.4, abs=1e-6)

    def test_a_row_height_override_sets_the_pitch(self):
        plotter = NPRankingPlot(self._frame(10), config={'row_height': 0.6})
        ax_pull, _ = plotter.draw()
        assert self._row_pitch(ax_pull, 10) == pytest.approx(0.6, abs=1e-6)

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
            'row_height': None, 'autosize_axis_labels': False,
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
            'autosize_row_labels': False, 'autosize_axis_labels': False,
        })
        ax_pull, _ = plotter.draw()
        assert ax_pull.figure.get_size_inches()[0] == pytest.approx(8.0)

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
