import copy
import pathlib

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from quickstats.plots import AbstractPlot, ForestPlot, PlottingError


def _data():
    """Single-series data: a nominal column plus one symmetric band."""
    return pd.DataFrame(
        {
            'mu': [1.0, 1.2, 0.9],
            'err': [0.2, 0.25, 0.15],
        },
        index=['chanA', 'chanB', 'chanC'],
    )


def _multi_data():
    """Two-series data: observed/expected, each with stat + syst bands."""
    return pd.DataFrame(
        {
            'obs': [1.04, 0.87], 'obs_stat': [0.08, 0.15],
            's_lo': [0.05, 0.09], 's_hi': [0.06, 0.11],
            'exp': [1.00, 1.00], 'exp_stat': [0.07, 0.14],
            'e_lo': [0.05, 0.08], 'e_hi': [0.05, 0.08],
        },
        index=['bbyy', 'bbtautau'],
    )


SINGLE_SPEC = {'bestfit': {'value': 'mu', 'total': 'err'}}
MULTI_SPEC = {
    'observed': {'value': 'obs', 'stat': 'obs_stat', 'syst': ('s_lo', 's_hi')},
    'expected': {'value': 'exp', 'stat': 'exp_stat', 'syst': ('e_lo', 'e_hi')},
}


class TestForestPlotBasics:
    """Construction, drawing and the framework hooks."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_draw_single_series(self):
        ax = ForestPlot(_data(), series_map=SINGLE_SPEC).draw(xlabel='x')
        assert [t.get_text() for t in ax.get_yticklabels()] == \
            ['chanA', 'chanB', 'chanC']
        markers = [line for line in ax.lines if line.get_marker() == 'o']
        assert len(markers) == 3
        # the pinned cycle keeps the traditional forest blue for a single
        # unmapped series
        assert markers[0].get_color() == 'hdbs:starcommandblue'

    def test_color_cycle_option_replaces_the_class_palette(self):
        from matplotlib.colors import to_rgba
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          color_cycle=['#123456', '#654321'])
        ax = plot.draw()
        markers = [line for line in ax.lines if line.get_marker() == 'o']
        assert to_rgba(markers[0].get_color()) == to_rgba('#123456')

    def test_draw_multi_series(self):
        ax = ForestPlot(_multi_data(), series_map=MULTI_SPEC).draw()
        markers = [line for line in ax.lines if line.get_marker() == 'o']
        assert len(markers) == 4  # 2 rows x 2 series
        # series are dodged: within a row the two series sit at distinct y
        ys = sorted({line.get_ydata()[0] for line in markers})
        assert len(ys) == 4

    def test_base_label_hook_not_shadowed(self):
        # the base label_map hook must stay reachable: an override with an
        # incompatible signature crashes every framework label resolution
        assert ForestPlot._lookup_label is AbstractPlot._lookup_label

    def test_add_series_incremental(self):
        plot = ForestPlot(_data())
        plot.add_series('bestfit', {'value': 'mu', 'total': 'err'})
        assert plot.draw() is not None
        with pytest.raises(ValueError, match='already declared'):
            plot.add_series('bestfit', {'value': 'mu'})

    def test_failed_add_series_rolls_back_the_series_name(self):
        # add_series registers the series name BEFORE it validates the
        # uncertainty names; a 'unc<N>' positional-alias name raises only
        # after the series name is already in the ledger. That registration
        # must roll back, or the name lingers as a phantom series (denying it
        # to every other role for the life of the plot).
        plot = ForestPlot(_data())
        with pytest.raises(ValueError, match='positional'):
            plot.add_series('sig', {'value': 'mu', 'unc1': 'err'})
        assert 'sig' not in plot._name_roles
        assert 'sig' not in plot._series_specs

    def test_failed_add_series_frees_name_for_another_role(self):
        # the failed name must be reusable in a different role. On a broken
        # rollback the phantom lingers as a series, so the next add_series,
        # which registers the same string as a row, would raise a spurious
        # series/row collision. A correct rollback lets it through.
        plot = ForestPlot(_data())      # rows chanA / chanB / chanC
        with pytest.raises(ValueError, match='positional'):
            plot.add_series('sig', {'value': 'mu', 'unc1': 'err'})
        assert 'sig' not in plot._name_roles
        plot.add_series('sig', {'value': 'mu', 'total': 'err'})
        assert plot.draw() is not None

    def test_early_add_series_failure_leaves_no_residue(self):
        # the spec-shape checks fire before any registration, so an early
        # failure must leave both the ledger and the spec map pristine
        plot = ForestPlot(_data())
        with pytest.raises(ValueError, match="missing the reserved 'value'"):
            plot.add_series('sig', {'total': 'err'})
        # the row names the data introduced stay; nothing of the series does
        assert set(plot._name_roles) == set(plot.rows)
        assert not plot._series_specs

    def test_no_series_raises(self):
        with pytest.raises(RuntimeError, match='no series declared'):
            ForestPlot(_data()).draw()

    def test_no_class_state_mutation(self):
        before = {
            name: copy.deepcopy(getattr(ForestPlot, name))
            for name in ('STYLES', 'CONFIG', 'COLOR_MAP', 'LABEL_MAP')
        }
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            color_map={'observed': 'k', 'bbyy.expected': 'red'},
            styles_map={'bbyy.observed': {'plot': {'markersize': 14}}},
            config={'show_values': True},
        )
        plot.draw(legend_merge={'observed': True})
        for name, value in before.items():
            assert getattr(ForestPlot, name) == value


class TestNamingValidation:
    """The naming-atom rules."""

    def test_dotted_row_raises_with_guidance(self):
        df = pd.DataFrame({'mu': [1.0], 'err': [0.1]}, index=['$m=125.09$'])
        with pytest.raises(ValueError, match='label_map value'):
            ForestPlot(df, series_map=SINGLE_SPEC)

    def test_series_row_collision(self):
        with pytest.raises(ValueError, match='both as a row and as a series'):
            ForestPlot(_data(), series_map={'chanA': {'value': 'mu', 'u': 'err'}})

    def test_reserved_series_name(self):
        with pytest.raises(ValueError, match='reserved'):
            ForestPlot(_data(), series_map={'target_label': {'value': 'mu'}})

    def test_series_named_value_is_legal(self):
        # 'value' is only the spec binding keyword, not a reserved atom;
        # a value column (or series) named 'value' is the common case
        df = pd.DataFrame({'value': [1.0], 'err': [0.1]}, index=['A'])
        plot = ForestPlot(df, series_map={'value': {'value': 'value',
                                                    'total': 'err'}})
        assert plot.draw() is not None

    def test_missing_columns_listed(self):
        # the columns are looked for when the series is drawn
        plot = ForestPlot(_data(), series_map={'s': {'value': 'nope',
                                                    'u': 'err'}})
        with pytest.raises(ValueError, match='missing required column'):
            plot.draw()

    def test_positional_alias_unc_name_rejected(self):
        # 'unc<N>' is the positional value-template alias shape; allowing it
        # could silently shadow the band's own number in a rendered value text
        with pytest.raises(ValueError, match='positional'):
            ForestPlot(_data(), series_map={'s': {'value': 'mu', 'unc2': 'err'}})

    def test_duplicate_index_rejected(self):
        df = pd.DataFrame({'mu': [1.0, 1.1], 'err': [0.1, 0.1]},
                          index=['A', 'A'])
        with pytest.raises(ValueError, match='duplicate row name'):
            ForestPlot(df, series_map=SINGLE_SPEC)

    def test_group_label_dotted_text_rejected(self):
        # a group label's text becomes a <text>.group_label domain in the
        # grammar, so it is a naming atom: a dot would split into two scopes
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC)
        with pytest.raises(ValueError, match='contains'):
            plot.draw(group_labels=[(0, 1, 'stat.syst')])

    def test_group_label_reserved_text_rejected(self):
        # the reserved role words may not name a group label
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC)
        with pytest.raises(ValueError, match='reserved'):
            plot.draw(group_labels=[(0, 1, 'group_label')])

    def test_group_label_series_collision_rejected(self):
        # one role only: a group label may not reuse a series name
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC)
        with pytest.raises(ValueError,
                           match='both as a series and as a group_label'):
            plot.draw(group_labels=[(0, 1, 'bestfit')])

    def test_group_label_series_collision_rejected_in_quick_form(self):
        # the quick form binds its series transiently, and the one-role
        # guard covers it for the whole draw: a group label named after the
        # live series (or one of its rows) is refused just as it is for a
        # declared series
        plot = ForestPlot(_data())
        with pytest.raises(ValueError,
                           match='both as a series and as a group_label'):
            plot.draw('mu', errors='err', group_labels=[(0, 1, 'mu')])
        plot = ForestPlot(_data())
        with pytest.raises(ValueError,
                           match='both as a row and as a group_label'):
            plot.draw('mu', errors='err', group_labels=[(0, 1, 'chanA')])

    def test_quick_form_names_freed_after_draw(self):
        # the quick form's atoms are bound for its draw only: afterwards the
        # names are free for a declared series, and a redraw does not clash
        plot = ForestPlot(_data())
        plot.draw('mu', errors='err')
        plot.draw('mu', errors='err')
        plot.add_series('fit', {'value': 'mu', 'total': 'err'})
        plot.draw()

    def test_group_label_legal_text_renders_and_redraws(self):
        # a dot-free, non-reserved, non-colliding label still renders, its
        # <text>.group_label color override still applies, and because the
        # atom is transient a redraw does not clash with itself
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          color_map={'grp.group_label': 'red'},
                          label_map={'grp': 'Group A'})
        for _ in range(2):
            ax = plot.draw(group_labels=[(0, 1, 'grp')])
            grp = [t for t in ax.texts if t.get_text() == 'Group A']
            assert grp and grp[0].get_color() == 'red'


class TestLegend:
    """Registry-routed legend entries, merging and ordering."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_registered_keys_and_labels(self):
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            label_map={'observed': 'Obs.', 'observed.stat': 'Stat. band',
                       'bbyy.observed': 'Obs. (bbyy)'},
        )
        plot.draw()
        # generic entries carry series-level labels; per-row entries carry
        # row-scoped labels; the same artist serves both without mutation
        assert plot.legend_data.get('observed').label == 'Obs.'
        assert plot.legend_data.get('observed.stat').label == 'Stat. band'
        assert plot.legend_data.get('bbyy.observed').label == 'Obs. (bbyy)'
        assert plot.legend_data.get('bbyy.observed.stat').label == 'Stat. band'
        assert (plot.legend_data.get('observed').handle
                is plot.legend_data.get('bbyy.observed').handle)

    def test_default_order_and_forced_draw(self):
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC)
        ax = plot.draw(legend_order=['observed', 'observed.stat'])
        assert [t.get_text() for t in ax.get_legend().get_texts()] == \
            ['observed', 'stat']

    def test_no_legend_by_default(self):
        ax = ForestPlot(_data(), series_map=SINGLE_SPEC).draw()
        assert ax.get_legend() is None

    def test_merge_all(self):
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            label_map={'observed': r'Obs. (stat $\oplus$ syst)'},
        )
        ax = plot.draw(legend_merge={'observed': True},
                       legend_order=['observed'])
        entry = plot.legend_data.get('observed')
        # merged handle = (bands..., marker), marker last so it paints on top
        assert isinstance(entry.handle, tuple)
        assert len(entry.handle) == 3
        assert entry.label == r'Obs. (stat $\oplus$ syst)'
        assert [t.get_text() for t in ax.get_legend().get_texts()] == \
            [r'Obs. (stat $\oplus$ syst)']

    def test_partial_merge_keeps_other_bands(self):
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC,
                          config={'draw_legend': True})
        plot.draw(legend_merge={'observed': ['stat']})
        assert len(plot.legend_data.get('observed').handle) == 2
        # the unmerged band keeps its own entry and stays in the default order
        assert plot.legend_data.get('observed.syst') is not None
        assert plot.legend_order == [
            'observed', 'observed.syst',
            'expected', 'expected.stat', 'expected.syst',
        ]

    @pytest.mark.parametrize('merge, match', [
        ({'nope': True}, 'not a drawn series'),
        ({'observed': ['value']}, 'always part of a merged entry'),
        ({'observed': ['other']}, 'not one of that series'),
        ({'observed': []}, 'is empty'),
    ])
    def test_merge_validation(self, merge, match):
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC)
        with pytest.raises((ValueError, TypeError), match=match):
            plot.draw(legend_merge=merge)

    def test_legend_order_validated(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC)
        with pytest.raises(ValueError, match='available entries'):
            plot.draw(legend_order=['typo'])

    def test_draw_legend_config_uses_default_order(self):
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC,
                          config={'draw_legend': True})
        ax = plot.draw(legend_merge={'observed': True})
        # the config toggle draws with the default order: per series, the
        # series entry then each unmerged band
        assert [t.get_text() for t in ax.get_legend().get_texts()] == \
            ['observed', 'expected', 'stat', 'syst']

    def test_default_order_includes_labeled_framework_artist(self):
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC,
                          config={'draw_legend': True})
        plot.add_vline(1.0, name='sm', label='SM prediction')
        ax = plot.draw(legend_merge={'observed': True})
        # a labeled add_vline trails the series/band entries in the default
        # legend, as it would under an explicit legend_order
        assert [t.get_text() for t in ax.get_legend().get_texts()] == \
            ['observed', 'expected', 'stat', 'syst', 'SM prediction']

    def test_auto_order_includes_labeled_framework_artist(self):
        # the 'auto' legend (>1 series, default config) names the series
        # alone; a labeled framework artist still trails it
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC)
        plot.add_vline(1.0, name='sm', label='SM prediction')
        ax = plot.draw()
        assert [t.get_text() for t in ax.get_legend().get_texts()] == \
            ['observed', 'expected', 'SM prediction']

    def test_default_order_excludes_unlabeled_framework_artist(self):
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC,
                          config={'draw_legend': True})
        plot.add_vline(1.0)  # anonymous (no label), so no legend entry
        ax = plot.draw(legend_merge={'observed': True})
        assert [t.get_text() for t in ax.get_legend().get_texts()] == \
            ['observed', 'expected', 'stat', 'syst']

    def test_explicit_order_still_names_framework_artist(self):
        # an explicit legend_order places the artist verbatim; it can lead
        # or sit anywhere
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC,
                          config={'draw_legend': True})
        plot.add_vline(1.0, name='sm', label='SM prediction')
        ax = plot.draw(legend_order=['sm', 'observed', 'expected'])
        assert [t.get_text() for t in ax.get_legend().get_texts()] == \
            ['SM prediction', 'observed', 'expected']


class TestColors:
    """The color chains: identity inheritance, band overrides, the cycle."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def _markers(self, ax):
        return [line for line in ax.lines if line.get_marker() == 'o']

    @staticmethod
    def _bar_color(errorbar_container):
        """The visible color of an errorbar band (its bar LineCollection)."""
        import matplotlib.colors as mcolors
        rgba = errorbar_container.lines[2][0].get_color()[0]
        return mcolors.to_hex(rgba)

    def test_series_identity_colors_marker_and_bands(self):
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            color_map={'observed': '#003049'},
        )
        ax = plot.draw()
        assert '#003049' in {m.get_color() for m in self._markers(ax)}
        # observed's bands inherit the identity color, overriding the
        # class's black ecolor
        assert self._bar_color(plot.legend_data.get('observed.stat').handle) \
            == '#003049'

    def test_generic_band_override_spans_series(self):
        import matplotlib.colors as mcolors
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            color_map={'syst': 'gray'},
        )
        plot.draw()
        for series in ('observed', 'expected'):
            handle = plot.legend_data.get(f'{series}.syst').handle
            assert self._bar_color(handle) == mcolors.to_hex('gray')

    def test_per_row_override_beats_series(self):
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            color_map={'observed': 'k', 'bbyy.observed': 'red'},
        )
        ax = plot.draw()
        colors = [m.get_color() for m in self._markers(ax)]
        assert 'red' in colors and 'k' in colors

    def test_cycle_stable_across_rows(self):
        # two unmapped series consume two cycle colors, each constant
        # across rows; redraw restarts the cycle identically
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC)
        first = [m.get_color() for m in self._markers(plot.draw())]
        again = [m.get_color() for m in self._markers(plot.draw())]
        assert first == again
        assert len(set(first)) == 2

    def test_band_chain_beats_series_identity(self):
        import matplotlib.colors as mcolors
        # the band's own chain ('stat') is more specific than the series
        # identity ('observed') and must win on the band while the marker
        # keeps the identity color
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            color_map={'observed': 'k', 'stat': 'red'},
        )
        ax = plot.draw()
        assert self._bar_color(plot.legend_data.get('observed.stat').handle) \
            == mcolors.to_hex('red')
        assert 'k' in {m.get_color() for m in self._markers(ax)}

    def test_series_offset_explicit_first_on_top(self):
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC,
                          config={'series_offset': 0.3})
        ax = plot.draw()
        # markers appear in draw order: (row0.observed, row0.expected,
        # row1.observed, row1.expected); rows sit at y=1 (top) and y=0,
        # and within a row the FIRST series is dodged UP by offset/2
        ys = [m.get_ydata()[0] for m in self._markers(ax)]
        assert ys[0] == pytest.approx(1 + 0.15)   # row0, observed (top)
        assert ys[1] == pytest.approx(1 - 0.15)   # row0, expected
        assert ys[2] == pytest.approx(0 + 0.15)   # row1, observed
        assert ys[3] == pytest.approx(0 - 0.15)   # row1, expected

    @pytest.mark.parametrize('n_series', [2, 3, 4, 5, 8])
    def test_auto_series_offset_never_groups_wrong_rows(self, n_series):
        # the default dodge sizes itself from the row gap and the series
        # count: the gap BETWEEN rows stays twice the gap WITHIN a row at
        # any count, so rows always read as groups and never interleave
        columns = {}
        for index in range(n_series):
            columns[f'v{index}'] = [1.0, 1.2]
            columns[f'e{index}'] = [0.05, 0.05]
        plot = ForestPlot(
            pd.DataFrame(columns, index=['r1', 'r2']),
            series_map={f'S{i}': {'value': f'v{i}', 'e': f'e{i}'}
                        for i in range(n_series)},
        )
        ys = sorted(m.get_ydata()[0] for m in self._markers(plot.draw()))
        bottom = [y for y in ys if y < 0.5]
        top = [y for y in ys if y >= 0.5]
        within_step = (max(bottom) - min(bottom)) / (n_series - 1)
        between = min(top) - max(bottom)
        assert between > 0                                  # never interleave
        assert between == pytest.approx(2 * within_step)    # groups read right

    def test_auto_series_offset_tracks_row_spacing(self):
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC)
        ys = sorted(m.get_ydata()[0] for m in self._markers(
            plot.draw(row_spacing=2.0)))
        # a wider row gap widens the dodge proportionally (gap / (N + 1))
        assert (ys[1] - ys[0]) == pytest.approx(2.0 / 3.0)


class TestTextStyleCollisions:
    """A user 'transform' in the text styles must not collide with the
    per-site transform, which is derived and always wins."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def _draw(self, **kwargs):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config={'show_values': True}, **kwargs)
        return plot.draw(group_labels=[(0, 1, 'grp')],
                         target_label_xpos=0.05)

    def test_a_user_transform_does_not_collide(self):
        from matplotlib.transforms import IdentityTransform
        ax = self._draw(styles={'text': {'transform': IdentityTransform()}})
        # value texts, inside target labels and the group label all drew,
        # in the derived blended transform rather than the user's
        assert ax.texts
        assert all(not isinstance(t.get_transform(), IdentityTransform)
                   for t in ax.texts)

    def test_the_default_texts_are_unchanged(self):
        from matplotlib.transforms import IdentityTransform
        default_texts = [t.get_text() for t in self._draw().texts]
        collided_texts = [t.get_text() for t in self._draw(
            styles={'text': {'transform': IdentityTransform()}}).texts]
        assert default_texts and default_texts == collided_texts


class TestDataForms:
    """The index gives the rows and each series names its own value and
    uncertainty columns."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_two_series_read_their_own_columns(self):
        df = pd.DataFrame({'x_mu': [1.0, 2.0], 'x_u': [0.1, 0.2],
                           'y_mu': [1.5, 2.5], 'y_u': [0.15, 0.25]},
                          index=['r1', 'r2'])
        plot = ForestPlot(df, series_map={'X': {'value': 'x_mu', 'u': 'x_u'},
                                          'Y': {'value': 'y_mu', 'u': 'y_u'}})
        ax = plot.draw()
        assert [t.get_text() for t in ax.get_yticklabels()] == ['r1', 'r2']
        assert len([line for line in ax.lines if line.get_marker() == 'o']) == 4

    def test_a_series_may_cover_only_some_rows(self):
        # an empty cell draws no marker for that series on that row, so
        # a series need not cover every row
        df = pd.DataFrame({'x_mu': [1.0, 2.0, 3.0], 'x_u': [0.1, 0.2, 0.3],
                           'y_mu': [1.5, np.nan, np.nan],
                           'y_u': [0.15, np.nan, np.nan]},
                          index=['r1', 'r2', 'r3'])
        plot = ForestPlot(df, series_map={'X': {'value': 'x_mu', 'u': 'x_u'},
                                          'Y': {'value': 'y_mu', 'u': 'y_u'}})
        ax = plot.draw()
        assert [t.get_text() for t in ax.get_yticklabels()] == \
            ['r1', 'r2', 'r3']
        assert len([line for line in ax.lines if line.get_marker() == 'o']) == 4

    def test_columns_no_series_names_are_ignored(self):
        df = pd.DataFrame({'mu': [1.0], 'u': [0.1], 'unused': [9.9]},
                          index=['r1'])
        ax = ForestPlot(df, series_map={'X': {'value': 'mu', 'u': 'u'}}).draw()
        assert len([line for line in ax.lines if line.get_marker() == 'o']) == 1

    def test_a_drawn_series_naming_a_missing_column_raises(self):
        df = pd.DataFrame({'mu': [1.0], 'u': [0.1]}, index=['r1'])
        plot = ForestPlot(df, series_map={'X': {'value': 'nope', 'u': 'u'}})
        with pytest.raises(ValueError, match='missing required column'):
            plot.draw()

    def test_a_series_not_drawn_is_not_checked(self):
        # only the requested series are read, so one the data cannot serve
        # is no error until it is asked for
        df = pd.DataFrame({'mu': [1.0], 'u': [0.1]}, index=['r1'])
        plot = ForestPlot(df, series_map={'X': {'value': 'mu', 'u': 'u'},
                                          'Y': {'value': 'absent'}})
        assert plot.draw(series=['X']) is not None
        with pytest.raises(ValueError, match='missing required column'):
            plot.draw(series=['X', 'Y'])

    def test_the_columns_are_checked_against_the_data_loaded_now(self):
        # the check follows the data, so a series valid for the frame it
        # was declared against is refused once that frame is replaced
        spec = {'X': {'value': 'mu', 'u': 'u'}}
        plot = ForestPlot(pd.DataFrame({'mu': [1.0], 'u': [0.1]},
                                       index=['r1']), series_map=spec)
        assert plot.draw() is not None
        plot.load_data(pd.DataFrame({'other': [1.0]}, index=['r1']))
        with pytest.raises(ValueError, match='missing required column'):
            plot.draw()

    def test_add_series_reads_the_same_frame(self):
        df = pd.DataFrame({'x_mu': [1.0], 'x_u': [0.1],
                           'y_mu': [2.0], 'y_u': [0.2]}, index=['r1'])
        plot = ForestPlot(df, series_map={'X': {'value': 'x_mu', 'u': 'x_u'}})
        plot.add_series('Y', {'value': 'y_mu', 'u': 'y_u'})
        ax = plot.draw()
        assert len([line for line in ax.lines if line.get_marker() == 'o']) == 2

    def test_a_mapping_of_frames_is_refused(self):
        # the constructor takes one frame, so a mapping is a caller error
        a = pd.DataFrame({'mu': [1.0], 'u': [0.1]}, index=['r1'])
        with pytest.raises(TypeError, match='a mapping of frames'):
            ForestPlot({'X': a}, series_map={'X': {'value': 'mu', 'u': 'u'}})

    def test_anything_a_frame_is_constructed_from_is_read(self):
        # a mapping of column to values and a list of row records both
        # construct a frame directly, so both are read rather than refused
        spec = {'X': {'value': 'mu', 'u': 'u'}}
        columns = ForestPlot({'mu': [1.0, 1.2], 'u': [0.1, 0.2]},
                             series_map=spec)
        records = ForestPlot([{'mu': 1.0, 'u': 0.1}, {'mu': 1.2, 'u': 0.2}],
                             series_map=spec)
        for plot in (columns, records):
            assert isinstance(plot.data, pd.DataFrame)
            assert plot.rows == ['0', '1']      # the index names the rows
            assert plot.draw() is not None

    def test_a_series_is_refused(self):
        # a Series is one column wide, so it cannot carry a plotted series'
        # values beside its uncertainties, even though pandas would convert
        # it into a one-column frame
        spec = {'X': {'value': 'mu', 'u': 'u'}}
        for data in (pd.Series([1.0, 1.2], index=['r1', 'r2'], name='mu'),
                     pd.Series([1.0, 1.2], index=['r1', 'r2'])):
            with pytest.raises(TypeError, match='holds a single column'):
                ForestPlot(data, series_map=spec)

    def test_a_path_is_refused(self):
        # the plot does not load files; the caller reads the frame
        spec = {'X': {'value': 'mu', 'u': 'u'}}
        for data in ('results.csv', pathlib.Path('results.csv')):
            with pytest.raises(TypeError, match='a path names a file'):
                ForestPlot(data, series_map=spec)

    def test_load_data_replaces_what_the_series_read(self):
        # the series read the loaded frame, so replacing it draws the new
        # values rather than the ones the plot was built with
        def frame(value):
            return pd.DataFrame({'mu': [value], 'u': [0.1]}, index=['r1'])

        plot = ForestPlot(frame(1.0),
                          series_map={'X': {'value': 'mu', 'u': 'u'}})
        plot.load_data(frame(9.0))
        ax = plot.draw()
        drawn = {line.get_xdata()[0] for line in ax.get_lines()
                 if len(line.get_xdata())}
        assert drawn == {8.9, 9.0, 9.1}             # value and band edges

    def test_load_data_rebinds_the_rows(self):
        # the rows belong to the data, so replacing it drops the names the
        # old index introduced and binds the new ones
        plot = ForestPlot(pd.DataFrame({'mu': [1.0], 'u': [0.1]},
                                       index=['before']),
                          series_map={'X': {'value': 'mu', 'u': 'u'}})
        plot.load_data(pd.DataFrame({'mu': [2.0], 'u': [0.2]},
                                    index=['after']))
        assert plot.rows == ['after']
        assert 'before' not in plot._name_roles

    def test_no_data_is_refused(self):
        # every series validates against the frame, so unlike a plot the
        # framework lets build before its data exists, this one has no
        # such state and says so rather than failing later
        with pytest.raises(TypeError, match='`data` is required'):
            ForestPlot(None, series_map={'X': {'value': 'mu', 'u': 'u'}})

    def test_a_spec_not_keyed_by_series_name_is_refused(self):
        df = pd.DataFrame({'mu': [1.0], 'u': [0.1]}, index=['r1'])
        with pytest.raises(ValueError, match='keyed by series name'):
            ForestPlot(df, series_map={'value': 'mu', 'u': 'u'})

    def test_nan_nominal_skips_entry(self):
        df = pd.DataFrame({'mu': [1.0, np.nan], 'u': [0.1, 0.2]},
                          index=['r1', 'r2'])
        ax = ForestPlot(df, series_map={'s': {'value': 'mu', 'u': 'u'}}).draw()
        assert len([line for line in ax.lines if line.get_marker() == 'o']) == 1

    def test_nan_uncertainty_raises(self):
        df = pd.DataFrame({'mu': [1.0], 'u': [np.nan]}, index=['r1'])
        with pytest.raises(ValueError, match='NaN uncertainty'):
            ForestPlot(df, series_map={'s': {'value': 'mu', 'u': 'u'}}).draw()

    def test_negative_uncertainty_raises(self):
        df = pd.DataFrame({'mu': [1.0], 'u': [-0.1]}, index=['r1'])
        with pytest.raises(ValueError, match='non-negative'):
            ForestPlot(df, series_map={'s': {'value': 'mu', 'u': 'u'}}).draw()

    def test_integer_index_coerced_to_str_rows(self):
        # an integer index (e.g. mass points) is a legal set of row names:
        # they are looked up whole, never parsed as dotted scopes. The
        # frame's index is coerced to str before it reaches _register_name
        # (a raw int would raise 'row name must be a non-empty string'),
        # so registration, `rows` and the frame.loc lookups all agree on
        # str labels.
        df = pd.DataFrame({'mu': [1.0, 1.2], 'err': [0.1, 0.15]},
                          index=[125, 250])
        plot = ForestPlot(df, series_map={'s': {'value': 'mu', 'u': 'err'}})
        assert plot.rows == ['125', '250']
        ax = plot.draw()
        assert [t.get_text() for t in ax.get_yticklabels()] == ['125', '250']
        assert len([line for line in ax.lines
                    if line.get_marker() == 'o']) == 2
        # the caller's frame is never mutated: its index stays integer
        assert list(df.index) == [125, 250]
        assert df.index.dtype == np.dtype('int64')


class TestTextObjects:
    """Value text, row names and group labels through the grammar."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_value_text_default_template(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config={'show_values': True})
        ax = plot.draw()
        assert [t.get_text() for t in ax.texts][:1] == [r'$1.00 \pm 0.20$']

    def test_value_text_custom_template_with_named_values(self):
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            config={'show_values': True},
            config_map={'expected': {'show_values': False}},
            label_map={
                'value_text': r'$%(value).2f^{+%(syst_hi).2f}_{-%(syst_lo).2f}$',
            },
        )
        ax = plot.draw()
        assert r'$1.04^{+0.06}_{-0.05}$' in [t.get_text() for t in ax.texts]

    def test_value_text_without_uncertainties_is_value_only(self):
        # the 'uncertainty_text' entry is blanked for a series without
        # uncertainties, so the default shows the bare value instead of a
        # dangling '\pm'
        plot = ForestPlot(_data(), series_map={'bestfit': {'value': 'mu'}},
                          config={'show_values': True})
        ax = plot.draw()
        texts = [t.get_text() for t in ax.texts]
        assert texts[:1] == ['$1.00$']
        assert all(r'\pm' not in text for text in texts)

    def test_uncertainty_text_is_overridable(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config={'show_values': True},
                          label_map={'uncertainty_text': r' \pm %(unc1_hi).3f'})
        ax = plot.draw()
        assert [t.get_text() for t in ax.texts][:1] == [r'$1.00 \pm 0.200$']

    def test_value_text_suppressed_by_none(self):
        # an explicit None template suppresses the text (stored-None map
        # semantics); set post-construction since the ctor merge drops None
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config={'show_values': True})
        plot.label_map['value_text'] = None
        assert list(plot.draw().texts) == []

    def test_row_display_names_and_styling(self):
        plot = ForestPlot(
            _data(), series_map=SINGLE_SPEC,
            label_map={'chanA': r'$b\bar{b}\gamma\gamma$'},
            color_map={'chanB.target_label': 'red'},
            styles={'chanA.target_label.yticklabel': {'fontsize': 30}},
        )
        ax = plot.draw()
        labels = {t.get_text(): t for t in ax.get_yticklabels()}
        assert r'$b\bar{b}\gamma\gamma$' in labels
        assert labels['chanB'].get_color() == 'red'
        assert labels[r'$b\bar{b}\gamma\gamma$'].get_fontsize() == 30

    def test_inline_row_names(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          color_map={'chanB.target_label': 'red'})
        ax = plot.draw(target_label_xpos=0.05)
        texts = {t.get_text(): t for t in ax.texts}
        assert set(texts) == {'chanA', 'chanB', 'chanC'}
        assert texts['chanB'].get_color() == 'red'
        assert all(t.get_text() == '' for t in ax.get_yticklabels())

    def test_group_labels(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          color_map={'grp.group_label': 'red'},
                          label_map={'grp': 'Group A'})
        ax = plot.draw(group_labels=[(0, 1, 'grp')])
        grp = [t for t in ax.texts if t.get_text() == 'Group A']
        assert grp and grp[0].get_color() == 'red'


class TestGroupLabelYPos:
    """Vertical placement of group labels within their block."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    @staticmethod
    def _frame():
        return pd.DataFrame(
            {'mu': [1.0, 1.2, 0.9, 1.1], 'err': [0.2, 0.25, 0.15, 0.1]},
            index=['r1', 'r2', 'r3', 'r4'],
        )

    @staticmethod
    def _label_y(ax, text='grp'):
        matches = [t for t in ax.texts if t.get_text() == text]
        assert len(matches) == 1
        return matches[0].get_position()[1]

    def test_default_keeps_the_terminal_row_midpoint(self):
        plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
        ax = plot.draw(group_labels=[(0, 2, 'grp')])
        assert self._label_y(ax) == pytest.approx(2.0)  # rows at y 3 and 1

    def test_default_midpoint_ignores_uneven_boundary_gaps(self):
        # None is the midpoint of the terminal rows, NOT the center of the
        # slot extent, even when the gaps around the block differ
        plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
        ax = plot.draw(group_labels=[(0, 1, 'grp')],
                       row_spacing=[1.0, 2.0, 1.0])
        # y positions 4, 3, 1, 0
        assert self._label_y(ax) == pytest.approx(3.5)

    def test_fraction_spans_the_block_extent(self):
        for fraction, expected in ((0.0, 3.5), (0.25, 2.75), (0.5, 2.0), (1.0, 0.5)):
            plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
            ax = plot.draw(group_labels=[(0, 2, 'grp')],
                           group_label_ypos=fraction)
            assert self._label_y(ax) == pytest.approx(expected), fraction
            plt.close('all')

    def test_strategies_name_the_fractions(self):
        for strategy, expected in (('top', 3.5), ('center', 2.0),
                                   ('middle', 2.0), ('bottom', 0.5)):
            plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
            ax = plot.draw(group_labels=[(0, 2, 'grp')],
                           group_label_ypos=strategy)
            assert self._label_y(ax) == pytest.approx(expected), strategy
            plt.close('all')

    def test_single_row_block_extent_is_its_slot(self):
        plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
        ax = plot.draw(group_labels=[(1, 1, 'grp')], group_label_ypos=0.25)
        # row r2 at y=2, slot 2.5..1.5
        assert self._label_y(ax) == pytest.approx(2.25)

    def test_extent_follows_uneven_boundary_gaps(self):
        # y positions 4, 3, 1, 0; the block edges take half the adjacent
        # gap, exactly as the row-band slots do
        plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
        ax = plot.draw(group_labels=[(0, 1, 'grp')],
                       group_label_ypos=0.0, row_spacing=[1.0, 2.0, 1.0])
        assert self._label_y(ax) == pytest.approx(4.5)
        plt.close('all')
        plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
        ax = plot.draw(group_labels=[(0, 1, 'grp')],
                       group_label_ypos=1.0, row_spacing=[1.0, 2.0, 1.0])
        assert self._label_y(ax) == pytest.approx(2.0)

    def test_per_label_sequence_mixes_numbers_and_strategies(self):
        plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
        ax = plot.draw(group_labels=[(0, 1, 'grpA'), (2, 3, 'grpB')],
                       group_label_ypos=['top', 0.5])
        assert self._label_y(ax, 'grpA') == pytest.approx(3.5)
        assert self._label_y(ax, 'grpB') == pytest.approx(0.5)

    def test_sequence_length_must_match(self):
        plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
        with pytest.raises(ValueError, match='group_label_ypos'):
            plot.draw(group_labels=[(0, 1, 'grp')],
                      group_label_ypos=[0.5, 0.5])

    def test_unknown_strategy_rejected(self):
        plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
        with pytest.raises(ValueError, match='strategy'):
            plot.draw(group_labels=[(0, 1, 'grp')], group_label_ypos='above')

    def test_wrong_type_rejected(self):
        plot = ForestPlot(self._frame(), series_map=SINGLE_SPEC)
        with pytest.raises(TypeError, match='group_label_ypos'):
            plot.draw(group_labels=[(0, 1, 'grp')],
                      group_label_ypos={'grp': 0.5})


class TestConfigScopes:
    """Per-scope config: band artists and per-series toggles."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    @staticmethod
    def _fills(ax):
        from matplotlib.collections import PolyCollection
        return [c for c in ax.collections if isinstance(c, PolyCollection)]

    @staticmethod
    def _value_texts(ax):
        return [t.get_text() for t in ax.texts if t.get_text()]

    def test_is_domain_scoped_config_helper(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC)
        assert plot.is_domain_scoped_config('show_values')
        assert plot.is_domain_scoped_config('error_artist')
        assert not plot.is_domain_scoped_config('draw_legend')
        assert not plot.is_domain_scoped_config('row_height')

    def test_show_values_row_series_scope(self):
        # config_map['<row>.<series>'] toggles show_values for that marker only;
        # the innermost scope names the series
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config_map={'chanA.bestfit': {'show_values': True}})
        assert self._value_texts(plot.draw()) == [r'$1.00 \pm 0.20$']

    def test_show_values_row_wildcard_scope(self):
        # config_map['<row>.*'] toggles show_values for every series of that row
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config_map={'chanB.*': {'show_values': True}})
        assert self._value_texts(plot.draw()) == [r'$1.20 \pm 0.25$']

    def test_show_values_partial_series_wildcard_scope(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config_map={'best*': {'show_values': True}})
        assert self._value_texts(plot.draw()) == [
            r'$1.00 \pm 0.20$', r'$1.20 \pm 0.25$', r'$0.90 \pm 0.15$']

    def test_show_values_series_scope_unchanged(self):
        # config_map['<series>'] keeps toggling show_values for every row
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config_map={'bestfit': {'show_values': True}})
        assert self._value_texts(plot.draw()) == [
            r'$1.00 \pm 0.20$', r'$1.20 \pm 0.25$', r'$0.90 \pm 0.15$']

    def test_bare_row_scope_rejected(self):
        # a bare <row> scope names a row where show_values requires a series;
        # the innermost-role check fires at draw, once the atoms are bound
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config_map={'chanA': {'show_values': True}})
        with pytest.raises(ValueError, match='must name a series'):
            plot.draw()

    def test_global_option_scope_rejected_when_supplied(self):
        # a global option (row_height) may not be scoped; rejected when the
        # config is supplied (config-init failure wraps it as PlottingError)
        with pytest.raises(
            PlottingError,
            match='cannot use a target prefix',
        ):
            ForestPlot(_multi_data(), series_map=MULTI_SPEC,
                       config_map={'observed': {'row_height': 2}})

    def test_config_dotted_scope_shorthand(self):
        # config['<domain>.<option>'] is config_map shorthand, exactly as a
        # dotted styles key is styles_map shorthand
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config={'chanA.bestfit.show_values': True})
        assert self._value_texts(plot.draw()) == [r'$1.00 \pm 0.20$']

    def test_config_dotted_shorthand_is_validated(self):
        # the dotted shorthand is validated like config_map: scoping a global
        # option through config is refused when supplied
        with pytest.raises(
            PlottingError,
            match='cannot use a target prefix',
        ):
            ForestPlot(_data(), series_map=SINGLE_SPEC,
                       config={'chanA.bestfit.row_height': 2})

    def test_error_artist_per_band(self):
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            config_map={'syst': {'error_artist': 'fill_between'}},
        )
        # every syst band (2 rows x 2 series) is a fill, stat bands stay bars
        assert len(self._fills(plot.draw())) == 4

    def test_error_artist_series_scope_beats_unc_scope(self):
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            config_map={'syst': {'error_artist': 'fill_between'},
                        'observed.syst': {'error_artist': 'errorbar'}},
        )
        # only expected's syst bands fill
        assert len(self._fills(plot.draw())) == 2

    def test_invalid_error_artist(self):
        plot = ForestPlot(
            _data(), series_map=SINGLE_SPEC,
            config_map={'total': {'error_artist': 'nope'}},
        )
        with pytest.raises(ValueError, match='unknown error artist'):
            plot.draw()


class TestQuickDrawForm:
    """The draw-time single-series binding: draw(value, errors=...)."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_value_only(self):
        ax = ForestPlot(_data()).draw('mu')
        assert len([line for line in ax.lines if line.get_marker() == 'o']) == 3

    @pytest.mark.parametrize('errors, expected_unc', [
        ('err', 'err'),                          # symmetric: named by column
        (('err', 'err'), 'error'),               # pair: named 'error'
        ({'stat': 'err'}, 'stat'),               # dict: caller-named
    ])
    def test_errors_forms(self, errors, expected_unc):
        plot = ForestPlot(_data())
        plot.draw('mu', errors=errors, legend_order=[f'mu.{expected_unc}'])
        assert plot.legend_data.get(f'mu.{expected_unc}') is not None

    def test_binding_is_per_draw(self):
        plot = ForestPlot(_data())
        plot.draw('mu', errors='err')
        plot.draw('mu', errors='err')   # no 'already declared'
        assert not plot._series_specs   # nothing persists between draws

    def test_failed_draw_leaves_no_residue(self):
        plot = ForestPlot(_data())
        with pytest.raises(ValueError, match='missing required column'):
            plot.draw('mu', errors='nope')
        assert plot.draw('mu', errors='err') is not None

    def test_rejected_with_declared_series(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC)
        with pytest.raises(ValueError, match='cannot be combined'):
            plot.draw('mu', errors='err')

    def test_errors_requires_value(self):
        with pytest.raises(ValueError, match='requires `value`'):
            ForestPlot(_data()).draw(errors='err')

    def test_quick_draw_value_column(self):
        # 'value' is the most common nominal column name; the quick form
        # must accept it directly
        df = pd.DataFrame({'value': [1.0], 'err': [0.1]}, index=['A'])
        assert ForestPlot(df).draw('value', errors='err') is not None

    def test_reserved_column_name_teaches_series_map(self):
        # only a column named like a reserved role word needs the
        # series_map form; the error prescribes it
        df = pd.DataFrame({'value_text': [1.0], 'err': [0.1]}, index=['A'])
        with pytest.raises(ValueError, match='series_map'):
            ForestPlot(df).draw('value_text', errors='err')
        ax = ForestPlot(df, series_map={'bestfit': {'value': 'value_text',
                                                    'total': 'err'}}).draw()
        assert ax is not None


class TestRowBandsAndGroupFrame:
    """Alternating row bands and the group-label frame."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    @staticmethod
    def _bands(ax):
        from matplotlib.patches import Rectangle
        return [p for p in ax.patches if isinstance(p, Rectangle)]

    @staticmethod
    def _band_colors(ax):
        import matplotlib.colors as mcolors
        return [
            mcolors.to_hex(band.get_facecolor())
            if band.get_facecolor()[3] else 'none'
            for band in TestRowBandsAndGroupFrame._bands(ax)
        ]

    def test_off_by_default(self):
        ax = ForestPlot(_data(), series_map=SINGLE_SPEC).draw()
        assert not self._bands(ax)
        ax2 = ForestPlot(_data(), series_map=SINGLE_SPEC).draw(
            group_labels=[(0, 1, 'grp')])
        grp = [t for t in ax2.texts if t.get_text() == 'grp'][0]
        assert grp.get_bbox_patch() is None

    def test_alternating_phases(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config={'draw_row_bands': True})
        ax = plot.draw()
        # every row is banded: primary (transparent) / secondary (gray)
        assert self._band_colors(ax) == ['none', '#ebebeb', 'none']
        bands = self._bands(ax)
        assert all(band.get_zorder() == 0 for band in bands)
        # each band covers its full row slot (half a gap each side)
        (_, y_lo), (_, y_hi) = bands[1].get_bbox().get_points()
        assert (y_lo, y_hi) == (pytest.approx(0.5), pytest.approx(1.5))

    def test_phase_color_control(self):
        plot = ForestPlot(
            _data(), series_map=SINGLE_SPEC,
            color_map={'primary.row_band': '#FFF8E7',
                       'secondary.row_band': '#E3F0FA'},
            config={'draw_row_bands': True},
        )
        assert self._band_colors(plot.draw()) == \
            ['#fff8e7', '#e3f0fa', '#fff8e7']

    def test_per_row_beats_phase(self):
        plot = ForestPlot(
            _data(), series_map=SINGLE_SPEC,
            color_map={'chanC.primary.row_band': '#FFE4E1'},
            config={'draw_row_bands': True},
        )
        assert self._band_colors(plot.draw()) == \
            ['none', '#ebebeb', '#ffe4e1']

    def test_band_styles_scope(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          styles={'row_band.axhspan': {'alpha': 0.4}},
                          config={'draw_row_bands': True})
        assert self._bands(plot.draw())[1].get_alpha() == 0.4

    def test_group_label_frame_default(self):
        import matplotlib.colors as mcolors
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          config={'draw_group_label_frame': True})
        ax = plot.draw(group_labels=[(0, 1, 'grp')])
        frame = [t for t in ax.texts if t.get_text() == 'grp'][0].get_bbox_patch()
        assert type(frame).__name__ == 'FancyBboxPatch'
        assert type(frame.get_boxstyle()).__name__ == 'Square'
        assert mcolors.to_hex(frame.get_facecolor()) == '#ffffff'
        assert mcolors.to_hex(frame.get_edgecolor()) == '#000000'

    def test_group_label_frame_boxstyle_is_matplotlib_vocabulary(self):
        plot = ForestPlot(
            _data(), series_map=SINGLE_SPEC,
            styles={'group_label_frame': {'boxstyle': 'round', 'pad': 0.6}},
            config={'draw_group_label_frame': True},
        )
        ax = plot.draw(group_labels=[(0, 1, 'grp')])
        frame = [t for t in ax.texts if t.get_text() == 'grp'][0].get_bbox_patch()
        assert type(frame.get_boxstyle()).__name__ == 'Round'
        assert frame.get_boxstyle().pad == pytest.approx(0.6)

    def test_unknown_boxstyle_rejected_by_matplotlib(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          styles={'group_label_frame': {'boxstyle': 'hexagon'}},
                          config={'draw_group_label_frame': True})
        with pytest.raises(ValueError, match='hexagon'):
            plot.draw(group_labels=[(0, 1, 'grp')])

    def test_user_bbox_beats_the_frame_default(self):
        import matplotlib.colors as mcolors
        plot = ForestPlot(
            _data(), series_map=SINGLE_SPEC,
            styles={'group_label.text': {'bbox': {'facecolor': 'yellow'}}},
            config={'group_label_frame': 'rectangle'},
        )
        ax = plot.draw(group_labels=[(0, 1, 'grp')])
        frame = [t for t in ax.texts if t.get_text() == 'grp'][0].get_bbox_patch()
        assert mcolors.to_hex(frame.get_facecolor()) == '#ffff00'


class TestAxisFurniture:
    """The title option and framework artists on a forest plot."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_title(self):
        plot = ForestPlot(_data(), series_map=SINGLE_SPEC,
                          styles={'title': {'fontweight': 'bold'}})
        ax = plot.draw(title='Associations')
        assert ax.get_title() == 'Associations'
        assert ax.title.get_fontweight() == 'bold'

    def test_registry_vlines(self):
        # arbitrary reference lines come from the shared artist registry,
        # styled by their registered name (no forest-specific API)
        from quickstats.plots.artists import VLine
        plot = ForestPlot(
            _data(), series_map=SINGLE_SPEC,
            styles={'zero.vline': {'color': 'black', 'linewidth': 1.2},
                    'grid.vline': {'color': '0.6', 'linestyle': '--'}},
        )
        plot.add_artist(VLine(x=0.0, ymin=0.0, ymax=1.0), name='zero')
        plot.add_artist(VLine(x=1.0, ymin=0.0, ymax=1.0), name='grid')
        ax = plot.draw()
        vlines = {
            line.get_xdata()[0]: line for line in ax.lines
            if len(set(line.get_xdata())) == 1 and line.get_marker() == 'None'
        }
        assert vlines[0.0].get_color() == 'black'
        assert vlines[1.0].get_linestyle() == '--'


class TestHonestDefaults:
    """The zero-config contract: the defaults a user gets with no options."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    @staticmethod
    def _rows(n):
        return pd.DataFrame(
            {'mu': np.linspace(0.9, 1.1, n), 'err': np.full(n, 0.1)},
            index=[f'r{i}' for i in range(n)],
        )

    @staticmethod
    def _inches_per_row(ax):
        fig_h = ax.figure.get_size_inches()[1]
        span = abs(np.subtract(*ax.get_ylim()))
        return ax.get_position().height * fig_h / span

    @staticmethod
    def _label_collisions(ax):
        """Pairs of row labels whose rendered boxes overlap."""
        figure = ax.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        boxes = sorted(
            (label.get_window_extent(renderer)
             for label in ax.get_yticklabels() if label.get_text()),
            key=lambda box: box.y0,
        )
        return sum(1 for lower, upper in zip(boxes, boxes[1:])
                   if lower.y1 > upper.y0)

    def test_figure_grows_with_row_count(self):
        # a forest plot is as tall as it has rows: the floor keeps the row
        # labels legible instead of collapsing them into each other
        small = ForestPlot(self._rows(5)).draw('mu', errors='err')
        big = ForestPlot(self._rows(40)).draw('mu', errors='err')
        assert small.figure.get_size_inches()[1] == 7.5   # already fits
        assert big.figure.get_size_inches()[1] > 11
        assert self._label_collisions(big) == 0

    @pytest.mark.parametrize('n', [5, 16, 23])
    def test_legible_row_counts_keep_the_default_height(self, n):
        # the floor is derived from the label height, so it fires only
        # when the labels would collide
        ax = ForestPlot(self._rows(n)).draw('mu', errors='err')
        assert ax.figure.get_size_inches()[1] == 7.5
        assert self._label_collisions(ax) == 0

    def test_floor_fires_exactly_when_labels_collide(self):
        # 24 rows is where the fixed-height figure first collides
        ax = ForestPlot(self._rows(24)).draw('mu', errors='err')
        assert ax.figure.get_size_inches()[1] > 7.5
        assert self._label_collisions(ax) == 0

    @pytest.mark.parametrize('labelsize, expected', [(10, 35), (16, 24),
                                                     (24, 16)])
    def test_floor_tracks_the_row_label_fontsize(self, labelsize, expected):
        # a bigger label needs more room, so the crossover moves with
        # the fontsize
        def height(n):
            return ForestPlot(
                self._rows(n), styles={'axis': {'labelsize': labelsize}},
            ).draw('mu', errors='err').figure.get_size_inches()[1]
        assert height(expected - 1) == 7.5
        assert height(expected) > 7.5

    def test_row_height_accepts_an_explicit_inches_per_row(self):
        ax = ForestPlot(self._rows(30),
                        config={'row_height': 0.5}).draw('mu', errors='err')
        assert self._inches_per_row(ax) == pytest.approx(0.5, abs=0.01)

    def test_row_height_rejects_unknown_strings(self):
        plot = ForestPlot(self._rows(3), config={'row_height': 'AUTO'})
        with pytest.raises(ValueError, match="a number or 'auto'"):
            plot.draw('mu', errors='err')

    def test_row_height_floor_never_shrinks(self):
        # row_spacing asks for a taller axis; the floor must not undo it
        wide = ForestPlot(self._rows(4)).draw('mu', errors='err',
                                              row_spacing=2.0)
        assert wide.figure.get_size_inches()[1] > 7.5

    @pytest.mark.parametrize('n, spacing', [(20, 2.0), (40, 4.0)])
    def test_row_spacing_plots_are_untouched_by_the_floor(self, n, spacing):
        # the floor counts ROWS, not y-range: row_spacing scales the range
        # and the height together, so a spaced plot already clears the floor
        # and must not be amplified by it
        plot, reference = ForestPlot(self._rows(n)), ForestPlot(self._rows(n))
        with_floor = plot.draw('mu', errors='err', row_spacing=spacing)
        reference.config['row_height'] = 0        # floor disabled
        without = reference.draw('mu', errors='err', row_spacing=spacing)
        assert with_floor.figure.get_size_inches()[1] == pytest.approx(
            without.figure.get_size_inches()[1])

    def test_ypad_in_row_units(self):
        # the y limits leave half a row gap each end at any row count,
        # instead of a fraction that grows without bound
        for n in (5, 40):
            ax = ForestPlot(self._rows(n)).draw('mu', errors='err')
            assert ax.get_ylim() == (pytest.approx(-0.5),
                                     pytest.approx(n - 1 + 0.5))

    def test_explicit_ypad_restores_fractional(self):
        # an explicit ypad opts back into fraction-of-range padding, which
        # scales with the value rather than with the rows
        rows = self._rows(5)
        tight = ForestPlot(rows).draw('mu', errors='err', ypad=(0.05, 0.05))
        loose = ForestPlot(rows).draw('mu', errors='err', ypad=(0.2, 0.2))
        assert tight.get_ylim() != (-0.5, 4.5)
        assert loose.get_ylim()[0] < tight.get_ylim()[0]
        assert loose.get_ylim()[1] > tight.get_ylim()[1]

    def test_legend_auto(self):
        # off for one series, on for several
        one = ForestPlot(self._rows(3)).draw('mu', errors='err')
        assert one.get_legend() is None
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC)
        ax = plot.draw()
        assert [t.get_text() for t in ax.get_legend().get_texts()] == \
            ['observed', 'expected']

    def test_legend_auto_overridden_both_ways(self):
        forced = ForestPlot(self._rows(3), config={'draw_legend': True})
        assert forced.draw('mu', errors='err').get_legend() is not None
        off = ForestPlot(_multi_data(), series_map=MULTI_SPEC,
                         config={'draw_legend': False})
        assert off.draw().get_legend() is None

    def test_band_color_follows_series_auto(self):
        import matplotlib.colors as mcolors
        # one series keeps the traditional black bars
        one = ForestPlot(self._rows(3),
                         series_map={'S': {'value': 'mu', 'err': 'err'}})
        one.draw()
        bar = one.legend_data.get('S.err').handle.lines[2][0]
        assert mcolors.to_hex(bar.get_color()[0]) == '#000000'
        # several series color their bars
        multi = ForestPlot(_multi_data(), series_map=MULTI_SPEC)
        multi.draw()
        colors = {
            mcolors.to_hex(
                multi.legend_data.get(f'{s}.stat').handle.lines[2][0].get_color()[0]
            )
            for s in ('observed', 'expected')
        }
        assert '#000000' not in colors and len(colors) == 2

    def test_band_color_follows_series_can_be_disabled(self):
        import matplotlib.colors as mcolors
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC,
                          config={'band_color_follows_series': False})
        plot.draw()
        bar = plot.legend_data.get('observed.stat').handle.lines[2][0]
        assert mcolors.to_hex(bar.get_color()[0]) == '#000000'

    def test_band_color_follows_series_per_series(self):
        import matplotlib.colors as mcolors
        # the toggle resolves per series, so config_map scopes it
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            config_map={'observed': {'band_color_follows_series': False}},
        )
        plot.draw()
        colors = {
            series: mcolors.to_hex(
                plot.legend_data.get(f'{series}.stat').handle.lines[2][0].get_color()[0]
            )
            for series in ('observed', 'expected')
        }
        assert colors['observed'] == '#000000'
        assert colors['expected'] != '#000000'

    @pytest.mark.parametrize('option', ['draw_legend',
                                        'band_color_follows_series'])
    def test_tri_state_rejects_unknown_strings(self, option):
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC,
                          config={option: 'AUTO'})
        with pytest.raises(ValueError, match="True, False or 'auto'"):
            plot.draw()

    def test_row_label_cap_cannot_squeeze_out_the_axes(self):
        plot = ForestPlot(self._rows(3), config={'row_label_max_width': 1.0})
        assert plot.draw('mu', errors='err').get_position().width > 0

    def test_type_styles_come_from_the_template(self):
        # neither entry is declared: the template's own hierarchy applies
        assert 'xlabel' not in ForestPlot.STYLES
        assert 'title' not in ForestPlot.STYLES
        styles = ForestPlot(self._rows(3)).styles
        assert styles['title']['fontsize'] > styles['xlabel']['fontsize']

    def test_row_label_margin_leaves_a_drawable_axes(self):
        # the cap bounds the left margin only; the width left over
        # depends also on the right margin
        import matplotlib.pyplot as plt
        previous = plt.rcParams['figure.subplot.right']
        plt.rcParams['figure.subplot.right'] = 0.75
        try:
            plot = ForestPlot(
                pd.DataFrame({'mu': [1.0] * 3, 'err': [0.2] * 3},
                             index=['A' * 200, 'b', 'c']),
                config={'row_label_max_width': 1.0},
            )
            assert plot.draw('mu', errors='err').get_position().width > 0
        finally:
            plt.rcParams['figure.subplot.right'] = previous

    def test_row_label_max_width_rejects_nan(self):
        plot = ForestPlot(self._rows(3),
                          config={'row_label_max_width': float('nan')})
        with pytest.raises(ValueError, match='finite'):
            plot.draw('mu', errors='err')

    def test_long_row_labels_fit_within_the_cap(self):
        df = pd.DataFrame(
            {'mu': [1.0, 1.1], 'err': [0.1, 0.1]},
            index=['Combined (all channels, 139 fb$^{-1}$)', 'Resolved'],
        )
        ax = ForestPlot(df).draw('mu', errors='err')
        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        left = min(label.get_window_extent(renderer).x0
                   for label in ax.get_yticklabels() if label.get_text())
        assert left >= 0

    def test_short_row_labels_keep_the_default_margin(self):
        ax = ForestPlot(self._rows(3)).draw('mu', errors='err')
        fig_w = ax.figure.get_size_inches()[0]
        assert ax.get_position().x0 * fig_w == pytest.approx(1.25, abs=0.01)


class TestRowLabelMargin:
    """The left-margin pad reads the y-tick length the render uses: the
    'y_axis_styles' value, not the template's flat 'axis' one."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    @staticmethod
    def _rows():
        labels = [f'a rather long channel label {i}' for i in range(3)]
        return pd.DataFrame(
            {'mu': [1.0, 1.2, 0.9], 'err': [0.2, 0.25, 0.15]}, index=labels)

    @staticmethod
    def _margin_inches(ax):
        return ax.get_position().x0 * ax.figure.get_size_inches()[0]

    def test_pad_matches_the_rendered_tick_length(self):
        from quickstats.plots.layout import AxesLayout
        ax = ForestPlot(self._rows()).draw('mu', errors='err')
        extents = AxesLayout(ax).sizes(ax.get_yticklabels())
        # the y axis renders 6pt major ticks (STYLES 'y_axis_styles'), not
        # the template's flat 16pt
        wanted = extents[:, 0].max() + 2 * 6 / 72.0
        assert self._margin_inches(ax) == pytest.approx(wanted)

    def test_pad_follows_a_user_tick_length(self):
        base = ForestPlot(self._rows()).draw('mu', errors='err')
        wide = ForestPlot(
            self._rows(),
            styles={'axis': {'y_axis_styles': {'major_length': 20}}},
        ).draw('mu', errors='err')
        assert self._margin_inches(wide) - self._margin_inches(base) == \
            pytest.approx(2 * 14 / 72.0)


class TestMarginGrowth:
    """The figure grows so row labels and value texts never run off it."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    # wider than the row_label_max_width cap allows at the default figsize
    LONG_LABEL = 'Combined measurement of the Higgs signal'

    @staticmethod
    def _frame(index=None):
        return pd.DataFrame(
            {'mu': [1.09, 0.98, 1.15, 1.02, 0.95],
             'err': [0.12, 0.21, 0.18, 0.10, 0.14]},
            index=list(index) if index is not None
            else ['chA', 'chB', 'chC', 'chD', 'chE'],
        )

    def test_long_row_labels_fit_the_figure(self):
        from quickstats.plots.layout import AxesLayout
        index = ['chA', self.LONG_LABEL, 'chC', 'chD', 'chE']
        ax = ForestPlot(self._frame(index)).draw('mu', errors='err')
        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labels = [
            label for label in ax.get_yticklabels() if label.get_text()
        ]
        assert labels
        for label in labels:
            assert label.get_window_extent(renderer).x0 >= 0
        # the figure absorbed the growth, and the margin fits the widest
        # label plus the tick-length pad exactly
        fig_w = fig.get_size_inches()[0]
        assert fig_w > 10.0
        sizes = AxesLayout(ax).sizes(labels)
        assert ax.get_position().x0 * fig_w == pytest.approx(
            sizes[:, 0].max() + 2 * 6 / 72.0)

    def test_value_texts_fit_the_figure(self):
        plot = ForestPlot(self._frame(), config={'show_values': True})
        ax = plot.draw('mu', errors='err')
        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_w_px = fig.get_size_inches()[0] * fig.dpi
        assert ax.texts
        for text in ax.texts:
            assert text.get_window_extent(renderer).x1 <= fig_w_px
        # the default value texts overflow the default width: the figure
        # grew rightward to fit them
        assert fig.get_size_inches()[0] > 10.0

    def test_value_text_growth_can_be_disabled(self):
        plot = ForestPlot(
            self._frame(),
            config={'show_values': True, 'autosize_value_texts': False},
        )
        ax = plot.draw('mu', errors='err')
        assert ax.figure.get_size_inches()[0] == pytest.approx(10.0)

    def test_short_default_layout_is_unchanged(self):
        ax = ForestPlot(self._frame()).draw('mu', errors='err')
        assert tuple(ax.figure.get_size_inches()) == \
            pytest.approx((10.0, 7.5))
        assert ax.get_position().bounds == \
            pytest.approx((0.125, 0.11, 0.775, 0.77))


class TestColorCycleContrast:
    """Every palette slot meets the WCAG 3:1 non-text contrast on white."""

    @staticmethod
    def _contrast_on_white(color):
        """WCAG 2.x contrast ratio of a color against white."""
        linear = [
            channel / 12.92 if channel <= 0.04045
            else ((channel + 0.055) / 1.055) ** 2.4
            for channel in matplotlib.colors.to_rgb(color)
        ]
        luminance = np.dot([0.2126, 0.7152, 0.0722], linear)
        return (1.0 + 0.05) / (luminance + 0.05)

    def test_every_cycle_slot_meets_non_text_contrast(self):
        for color in ForestPlot.COLOR_CYCLE:
            assert self._contrast_on_white(color) >= 3.0, color
