import copy

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from quickstats.plots import AbstractPlot, ForestPlot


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
        with pytest.raises(ValueError, match='both as a series and as a row'):
            ForestPlot(_data(), series_map={'chanA': {'value': 'mu', 'u': 'err'}})

    def test_reserved_series_name(self):
        with pytest.raises(ValueError, match='reserved'):
            ForestPlot(_data(), series_map={'target_label': {'value': 'mu'}})

    def test_series_named_value_is_legal(self):
        # 'value' is only the spec binding keyword, not a reserved atom --
        # a value column (or series) named 'value' is the common case
        df = pd.DataFrame({'value': [1.0], 'err': [0.1]}, index=['A'])
        plot = ForestPlot(df, series_map={'value': {'value': 'value',
                                                    'total': 'err'}})
        assert plot.draw() is not None

    def test_missing_columns_listed(self):
        with pytest.raises(ValueError, match='missing required column'):
            ForestPlot(_data(), series_map={'s': {'value': 'nope', 'u': 'err'}})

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
        plot = ForestPlot(_multi_data(), series_map=MULTI_SPEC)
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


class TestColours:
    """The colour chains: identity inheritance, band overrides, the cycle."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def _markers(self, ax):
        return [line for line in ax.lines if line.get_marker() == 'o']

    @staticmethod
    def _bar_color(errorbar_container):
        """The visible colour of an errorbar band (its bar LineCollection)."""
        import matplotlib.colors as mcolors
        rgba = errorbar_container.lines[2][0].get_color()[0]
        return mcolors.to_hex(rgba)

    def test_series_identity_colours_marker_and_bands(self):
        import matplotlib.colors as mcolors
        plot = ForestPlot(
            _multi_data(), series_map=MULTI_SPEC,
            color_map={'observed': '#003049'},
        )
        ax = plot.draw()
        assert '#003049' in {m.get_color() for m in self._markers(ax)}
        # observed's bands inherit the identity colour (overriding the
        # default black ecolor); expected's stay the styles' black
        assert self._bar_color(plot.legend_data.get('observed.stat').handle) \
            == '#003049'
        assert self._bar_color(plot.legend_data.get('expected.stat').handle) \
            == mcolors.to_hex('k')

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
        # two unmapped series consume two cycle colours, each constant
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
        # keeps the identity colour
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


class TestDataForms:
    """Wide frame vs dict-of-frames, shared specs, and sparse series."""

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_dict_data_shared_spec(self):
        a = pd.DataFrame({'mu': [1.0, 2.0], 'u': [0.1, 0.2]},
                         index=['r1', 'r2'])
        b = pd.DataFrame({'mu': [3.0]}, index=['r3']).assign(u=0.3)
        plot = ForestPlot({'X': a, 'Y': b}, series_map={'value': 'mu', 'u': 'u'})
        ax = plot.draw()
        # rows = index union in first-seen order
        assert [t.get_text() for t in ax.get_yticklabels()] == \
            ['r1', 'r2', 'r3']
        # sparse: Y has no r1/r2 entry, X has no r3 -> 3 markers total
        assert len([line for line in ax.lines if line.get_marker() == 'o']) == 3

    def test_dict_data_missing_spec_raises(self):
        a = pd.DataFrame({'mu': [1.0], 'u': [0.1]}, index=['r1'])
        with pytest.raises(ValueError, match='no data'):
            ForestPlot({'X': a}, series_map={'Z': {'value': 'mu', 'u': 'u'}})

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
    def _band_colours(ax):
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
        # every row is banded: primary (transparent) / secondary (grey)
        assert self._band_colours(ax) == ['none', '#ebebeb', 'none']
        bands = self._bands(ax)
        assert all(band.get_zorder() == 0 for band in bands)
        # each band covers its full row slot (half a gap each side)
        (_, y_lo), (_, y_hi) = bands[1].get_bbox().get_points()
        assert (y_lo, y_hi) == (pytest.approx(0.5), pytest.approx(1.5))

    def test_phase_colour_control(self):
        plot = ForestPlot(
            _data(), series_map=SINGLE_SPEC,
            color_map={'primary.row_band': '#FFF8E7',
                       'secondary.row_band': '#E3F0FA'},
            config={'draw_row_bands': True},
        )
        assert self._band_colours(plot.draw()) == \
            ['#fff8e7', '#e3f0fa', '#fff8e7']

    def test_per_row_beats_phase(self):
        plot = ForestPlot(
            _data(), series_map=SINGLE_SPEC,
            color_map={'chanC.primary.row_band': '#FFE4E1'},
            config={'draw_row_bands': True},
        )
        assert self._band_colours(plot.draw()) == \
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
        # styled by their registered name — no forest-specific API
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
