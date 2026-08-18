"""Characterization tests for NPRankingPlot's rendered output.

NPRankingPlot has no other tests and its only consumer is the run_pulls CLI,
which writes files. These pin the structure of a drawn page (an instance's
draw(data), which renders onto the figure) so framework changes can be
checked behaviour-preserving. The assertions are computed from the synthetic
input (pull positions, label text, colours from the class maps) rather than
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
    the correlated and anticorrelated impact branches are exercised."""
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


class TestNPRankingRender:
    """The structure of a drawn page: pull axis, impact twin axis, sigma
    lines, NP labels, the registry legend and the analysis label."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        import matplotlib.pyplot as plt
        yield
        plt.close('all')

    def test_draw_returns_a_pull_and_an_impact_axis(self):
        plotter = NPRankingPlot()
        ax_pull, ax_impact = plotter.draw(_data())
        assert plotter.figure.get_axes() == [ax_pull, ax_impact]

    def test_pull_markers_sit_at_the_pull_values(self):
        ax_pull, _ = NPRankingPlot().draw(_data())
        markers = ax_pull.containers[0][0]
        assert [float(v) for v in np.asarray(markers.get_xdata())] == PULL_VALUES
        assert markers.get_marker() == 'o'
        assert markers.get_color() == 'k'

    def test_nuisance_labels_are_the_impact_axis_ticklabels(self):
        _, ax_impact = NPRankingPlot().draw(_data())
        labels = [t.get_text() for t in ax_impact.get_yticklabels()
                  if t.get_text()]
        assert labels == NP_LABELS

    def test_impact_bars_are_drawn_on_the_twin_axis(self):
        _, ax_impact = NPRankingPlot().draw(_data())
        assert _impact_bar_count(ax_impact) > 0

    def test_sigma_lines_at_minus_one_zero_and_one(self):
        ax_pull, _ = NPRankingPlot().draw(_data())
        assert {-1.0, 0.0, 1.0} <= _vertical_line_positions(ax_pull)

    def test_x_range_follows_theta_max(self):
        ax_pull, _ = NPRankingPlot().draw(_data(), theta_max=3)
        assert ax_pull.get_xlim() == (-3.0, 3.0)

    def test_no_analysis_label_by_default(self):
        ax_pull, _ = NPRankingPlot().draw(_data())
        assert not ax_pull.texts

    def test_analysis_and_rank_labels_drawn_when_configured(self):
        plotter = NPRankingPlot()
        plotter.add_analysis_label(collab='ATLAS', status='int')
        ax_pull, _ = plotter.draw(_data())
        texts = {t.get_text() for t in ax_pull.texts}
        assert 'ATLAS' in texts
        assert 'Rank 1 to 3' in texts

    def test_legend_lists_the_standard_entries(self):
        ax_pull, _ = NPRankingPlot().draw(_data())
        texts = _legend_texts(ax_pull)
        for expected in ('Nuis. Param. Pull', '1 standard deviation',
                         'Prefit impact (correlated)',
                         'Postfit impact (anticorrelated)'):
            assert expected in texts

    def test_sigma_labels_when_correlation_off(self):
        ax_pull, _ = NPRankingPlot(config={'correlation': False}).draw(_data())
        texts = _legend_texts(ax_pull)
        assert r'Prefit impact ($\theta = \hat{\theta}+\Delta\theta$)' in texts

    def test_show_sigma_false_drops_the_one_sigma_legend_entry(self):
        ax_pull, _ = NPRankingPlot(config={'show_sigma': False}).draw(_data())
        assert '1 standard deviation' not in _legend_texts(ax_pull)

    def test_no_impact_hides_the_impact_axis_and_bars(self):
        plotter = NPRankingPlot(config={'show_prefit': False, 'show_postfit': False})
        ax_pull, ax_impact = plotter.draw(_data())
        assert ax_impact.get_xaxis().get_visible() is False
        assert _impact_bar_count(ax_impact) == 0
        assert 'Prefit impact (correlated)' not in _legend_texts(ax_pull)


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
            styles_map={'pull': {'errorbar': {'marker': 's'}}}
        )
        ax_pull, _ = plotter.draw(_data())
        assert ax_pull.containers[0][0].get_marker() == 's'

    def test_color_map_override_lands_on_the_artist(self):
        plotter = NPRankingPlot(color_map={'pull': 'b'})
        ax_pull, _ = plotter.draw(_data())
        assert ax_pull.containers[0][0].get_color() == 'b'

    def test_label_map_override_lands_in_the_legend(self):
        plotter = NPRankingPlot(label_map={'pull': 'Pull override'})
        ax_pull, _ = plotter.draw(_data())
        assert 'Pull override' in _legend_texts(ax_pull)

    def test_config_override_drops_the_sigma_lines(self):
        plotter = NPRankingPlot(config={'sigma_lines': False})
        ax_pull, _ = plotter.draw(_data())
        assert not _vertical_line_positions(ax_pull)

    def test_user_styles_do_not_collide_with_derived_values(self):
        plotter = NPRankingPlot(
            styles_map={'pull': {'errorbar': {'zorder': 5, 'color': 'g'}}}
        )
        ax_pull, _ = plotter.draw(_data())
        # matplotlib draws the marker line 0.1 above the errorbar zorder
        assert ax_pull.containers[0][0].get_zorder() == pytest.approx(5.1)

    def test_add_analysis_label_accepts_a_preset_name(self):
        plotter = NPRankingPlot()
        plotter.add_analysis_label('atlas_run2')
        assert plotter.has_artist('analysis_label')
        ax_pull, _ = plotter.draw(_data())
        assert any('13 TeV' in t.get_text() for t in ax_pull.texts)

    def test_shade_zorder_override_does_not_collide(self):
        plotter = NPRankingPlot(styles={'shade': {'zorder': 0}})
        _, ax_impact = plotter.draw(_data())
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
        _, ax_impact = NPRankingPlot(template='trex').draw(_data())
        facecolors = {
            patch.get_facecolor()
            for container in ax_impact.containers for patch in container
        }
        assert matplotlib.colors.to_rgba('#00FFFF', alpha=0.6) in facecolors

    def test_use_template_applies_to_a_built_instance(self):
        plotter = NPRankingPlot()
        plotter.use_template('trex')
        _, ax_impact = plotter.draw(_data())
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
            styles_map={'pull': {'errorbar': {'marker': 's'}}},
            color_map={'one_sigma': 'm'},
        )
        plotter.draw(_data())
        plotter.draw(_data(), theta_max=3)
        for name, expected in snapshot.items():
            assert getattr(NPRankingPlot, name) == expected

    def test_draw_without_data_uses_the_loaded_rows(self):
        plotter = NPRankingPlot(data=_data())
        ax_pull, _ = plotter.draw()
        markers = ax_pull.containers[0][0]
        # ranked by total postfit impact, bottom row first
        assert len(np.asarray(markers.get_xdata())) == len(NP_LABELS)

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


class TestNPRankingDefectFixes:
    """The three defects that survived the framework migration: a non-unit
    row height, relative impacts with a degenerate POI, and an empty
    ranking claiming a saved file."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        import matplotlib.pyplot as plt
        yield
        plt.close('all')

    @pytest.mark.parametrize('height', [0.8, 0.7, 1.5])
    def test_non_unit_height_scales_the_row_grid(self, height):
        padding = 7
        ax_pull, _ = NPRankingPlot().draw(_data(), height=height, padding=padding)
        markers = ax_pull.containers[0][0]
        y = np.asarray(markers.get_ydata(), dtype=float)
        assert np.allclose(y, np.arange(len(NP_LABELS)) * height)
        n = len(NP_LABELS)
        assert ax_pull.get_ylim() == pytest.approx(
            (-padding * height, n * height + height / 2)
        )

    def test_non_unit_height_shade_rows_match_the_row_height(self):
        height = 0.8
        _, ax_impact = NPRankingPlot().draw(_data(), height=height)
        bar_patches = {id(p) for c in ax_impact.containers for p in c}
        shade_heights = {round(p.get_height(), 6) for p in ax_impact.patches
                         if id(p) not in bar_patches}
        assert shade_heights == {height}

    def test_relative_impacts_scale_by_poi_hat(self):
        df = _data()
        df['poi_hat'] = 2.0
        absolute = NPRankingPlot().draw(df)
        widths_abs = sorted(p.get_width() for c in absolute[1].containers for p in c)
        import matplotlib.pyplot as plt
        plt.close('all')
        relative = NPRankingPlot(config={'relative': True}).draw(df)
        widths_rel = sorted(p.get_width() for c in relative[1].containers for p in c)
        assert np.allclose(widths_rel, np.asarray(widths_abs) / 2.0)

    def test_relative_with_zero_poi_hat_raises(self):
        df = _data()
        df['poi_hat'] = 0.0
        with pytest.raises(ValueError, match='poi_hat'):
            NPRankingPlot(config={'relative': True}).draw(df)

    def test_relative_with_nan_poi_hat_raises(self):
        df = _data()
        df['poi_hat'] = [2.0, float('nan'), 2.0]
        with pytest.raises(ValueError, match='poi_hat'):
            NPRankingPlot(config={'relative': True}).draw(df)

    def test_non_positive_height_raises(self):
        with pytest.raises(ValueError, match='height'):
            NPRankingPlot().draw(_data(), height=0.0)
        with pytest.raises(ValueError, match='height'):
            NPRankingPlot().draw(_data(), height=-1.0)

    def test_spacing_reaching_the_row_height_raises(self):
        """A spacing at or above the row height would invert the impact
        bars (their height is height - spacing)."""
        with pytest.raises(ValueError, match='spacing'):
            NPRankingPlot().draw(_data(), height=1.0, spacing=1.5)
        with pytest.raises(ValueError, match='spacing'):
            NPRankingPlot().draw(_data(), height=1.0, spacing=1.0)
        with pytest.raises(ValueError, match='spacing'):
            NPRankingPlot().draw(_data(), spacing=-0.1)

    def test_valid_spacing_thins_the_bars(self):
        _, ax_impact = NPRankingPlot().draw(_data(), height=1.0, spacing=0.4)
        bar_heights = {round(p.get_height(), 6)
                       for c in ax_impact.containers for p in c}
        assert bar_heights <= {0.6, 0.3}  # full bars, halved when onesided

    def test_relative_without_poi_hat_column_raises(self):
        with pytest.raises(ValueError, match='poi_hat'):
            NPRankingPlot(config={'relative': True}).draw(_data())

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
        first_rows = [t.get_text() for t in pages[0][1].get_yticklabels()
                      if t.get_text()]
        second_rows = [t.get_text() for t in pages[1][1].get_yticklabels()
                       if t.get_text()]
        assert len(first_rows) == 2 and len(second_rows) == 1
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
    """Both inputs go through load_data: a frame of pull results, or the
    directory the results are read from."""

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
