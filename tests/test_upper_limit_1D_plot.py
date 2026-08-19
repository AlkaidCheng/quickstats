"""Tests for UpperLimit1DPlot's user styling channels."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import UpperLimit1DPlot


@pytest.fixture
def limits():
    """Benchmark-indexed limits in the class's default column layout."""
    return pd.DataFrame(
        {"obs": [1.0, 2.0, 1.5], "0": [1.1, 1.8, 1.4],
         "-1": [0.8, 1.3, 1.0], "1": [1.5, 2.5, 1.9],
         "-2": [0.6, 1.0, 0.8], "2": [2.0, 3.2, 2.4]},
        index=["bbyy", "bbtautau", "bbbb"],
    )


def _markevery(ax):
    return [line.get_markevery() for line in ax.lines
            if line.get_markevery() is not None]


class TestMarkeveryIsOverridable:
    """markevery is a default, not a literal welded into the draw call."""

    def test_default_marks_the_central_point(self, limits):
        assert _markevery(UpperLimit1DPlot(limits).draw())[0] == [1]

    def test_user_styles_win(self, limits):
        plot = UpperLimit1DPlot(limits, styles={'plot': {'markevery': [0, 1, 2]}})
        assert _markevery(plot.draw())[0] == [0, 1, 2]

    def test_styles_map_scopes_per_target(self, limits):
        # the mapped target takes the override; the rest keep the default
        plot = UpperLimit1DPlot(
            limits, styles_map={'observed': {'plot': {'markevery': [0, 2]}}})
        marks = _markevery(plot.draw())
        assert [0, 2] in marks
        assert [1] in marks


class TestTextAndHlineAreOverridable:
    """Every draw site takes its literal as a default, not a fixed argument."""

    def test_text_transform_via_styles(self, limits):
        plot = UpperLimit1DPlot(limits, styles={'text': {'transform': None}})
        assert plot.draw() is not None

    def test_text_transform_via_styles_map(self, limits):
        plot = UpperLimit1DPlot(
            limits, styles_map={'header': {'text': {'transform': None}}})
        assert plot.draw() is not None

    def test_hline_color_comes_from_the_color_map(self, limits):
        # color is the color map's channel; it outranks a styles entry
        import matplotlib.colors as mcolors
        plot = UpperLimit1DPlot(limits, color_map={'hline': 'red'})
        ax = plot.draw()
        dashed = [mcolors.to_hex(line.get_color()) for line in ax.lines
                  if line.get_linestyle() == '--']
        assert '#ff0000' in dashed

    def test_hline_line_options_come_from_styles(self, limits):
        # everything about the line that is not its color stays in styles
        plot = UpperLimit1DPlot(limits, styles={'hline': {'ls': ':', 'lw': 3}})
        ax = plot.draw()
        assert any(line.get_linewidth() == 3 and line.get_linestyle() == ':'
                   for line in ax.lines)

    def test_hline_keeps_its_default_color(self, limits):
        import matplotlib.colors as mcolors
        ax = UpperLimit1DPlot(limits).draw()
        dashed = [mcolors.to_hex(line.get_color()) for line in ax.lines
                  if line.get_linestyle() == '--']
        assert '#ff0000' not in dashed


class TestAddReferenceLimitStyles:
    """Both style arguments are optional, and independently so."""

    @pytest.mark.parametrize('styles', [
        {},
        {'plot_styles': {'color': 'red'}},
        {'fill_styles': {'alpha': 0.2}},
        {'plot_styles': {'color': 'red'}, 'fill_styles': {'alpha': 0.2}},
    ])
    def test_style_arguments_are_optional(self, limits, styles):
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.0, xerrlo=0.1, xerrhi=0.1,
                                 label='SM', name='sm', **styles)
        assert plot.draw() is not None

    def test_without_uncertainty(self, limits):
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.0, label='SM', name='sm')
        assert plot.draw() is not None

    def test_supplied_styles_reach_the_artist(self, limits):
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.0, xerrlo=0.1, xerrhi=0.1, label='SM',
                                 name='sm', plot_styles={'linewidth': 4})
        ax = plot.draw()
        assert any(line.get_linewidth() == 4 for line in ax.lines)


class TestMapKeysAreTargetKeyed:
    """The maps are keyed by the target, not by a legacy prefix."""

    def test_no_legacy_prefixes_remain(self):
        for key in UpperLimit1DPlot.COLOR_MAP:
            assert not key.startswith('artist.')
        for key in UpperLimit1DPlot.LABEL_MAP:
            assert not key.startswith(('legend.', 'text.'))

    def test_color_map_is_keyed_by_target(self, limits):
        import matplotlib.colors as mcolors
        plot = UpperLimit1DPlot(limits, color_map={'2sigma': 'red'})
        ax = plot.draw()
        faces = {mcolors.to_hex(color)
                 for coll in ax.collections if 'Poly' in type(coll).__name__
                 for color in coll.get_facecolor()}
        assert '#ff0000' in faces

    def test_a_column_carries_a_legend_label_and_a_header(self, limits):
        # the domain grammar keeps the two apart where the prefix used to
        plot = UpperLimit1DPlot(
            limits, label_map={'observed': 'My observed', 'header.observed': 'O.'})
        ax = plot.draw()
        assert 'My observed' in [t.get_text() for t in ax.get_legend().get_texts()]
        assert any(t.get_text() == 'O.' for t in ax.texts)

    def test_default_headers_still_render(self, limits):
        ax = UpperLimit1DPlot(limits).draw()
        rendered = {t.get_text() for t in ax.texts}
        assert {'Exp.', 'Obs.'} <= rendered


class TestRowAndColumnRoles:
    """A row and a column are both looked up whole in the label map, so one
    name meaning both would resolve the column's label for the row."""

    @staticmethod
    def _limits(index):
        n = len(index)
        return pd.DataFrame(
            {'obs': np.linspace(1, 2, n), '0': np.linspace(1, 2, n),
             '-1': np.linspace(.5, 1, n), '1': np.linspace(1.5, 2.5, n),
             '-2': np.linspace(.2, .7, n), '2': np.linspace(1.8, 2.8, n)},
            index=index)

    def _ticks(self, plot):
        plot.draw()
        return [t.get_text() for t in plot.axes[0].get_yticklabels()]

    @pytest.mark.parametrize('name', ['expected', 'observed', '1sigma', '2sigma'])
    def test_a_row_named_after_a_column_is_refused(self, name):
        plot = UpperLimit1DPlot(self._limits([name, 'chanB']))
        with pytest.raises(ValueError, match='both as a column and as a row'):
            plot.draw()

    def test_the_column_label_was_what_it_took(self, name='expected'):
        # what the refusal closes: the row's tick label became the column's
        # legend label
        plot = UpperLimit1DPlot(self._limits(['chanA']))
        assert plot.get_target_label('expected') == 'Expected limit (95% CL)'

    def test_an_ordinary_row_is_unaffected(self):
        plot = UpperLimit1DPlot(self._limits(['bbyy', 'bbtautau']))
        assert self._ticks(plot) == ['bbyy', 'bbtautau']

    # A row is a name, never a domain.

    def test_a_numeric_row_is_accepted(self):
        # a row never becomes a domain component, so the separator the dotted
        # grammar owns has no claim on it: '125.09' is a mass point
        plot = UpperLimit1DPlot(self._limits(['125.09', '250.09']))
        assert self._ticks(plot) == ['125.09', '250.09']

    def test_a_numeric_row_is_still_addressable(self):
        plot = UpperLimit1DPlot(self._limits(['125.09']),
                                label_map={'125.09': r'$m_H = 125.09$'})
        assert self._ticks(plot) == [r'$m_H = 125.09$']

    def test_two_rows_sharing_a_decimal_do_not_collide(self):
        # they would, if a row cascaded: '09' is a suffix of both
        plot = UpperLimit1DPlot(self._limits(['125.09', '250.09']),
                                label_map={'09': 'SHARED SUFFIX'})
        assert self._ticks(plot) == ['125.09', '250.09']

    # Lifetimes.

    def test_a_column_is_persistent_and_a_row_is_transient(self):
        plot = UpperLimit1DPlot(self._limits(['chanA']))
        plot.draw()
        assert plot._name_roles['expected'] == ('column', False)

    def test_a_redraw_rebinds_the_rows(self):
        plot = UpperLimit1DPlot(self._limits(['chanA']))
        plot.draw()
        plot.draw()
        assert self._ticks(plot) == ['chanA']

    def test_the_tick_label_resolves_through_the_map(self):
        plot = UpperLimit1DPlot(self._limits(['chanA']),
                                label_map={'chanA': 'Channel A'})
        assert self._ticks(plot) == ['Channel A']


class TestColumnMapComposition:
    """COLUMN_MAP composes like its sibling maps: merged up the MRO, then
    overridden by the constructor option."""

    @staticmethod
    def _renamed(limits, **renames):
        return limits.rename(columns=renames)

    def test_the_default_map_is_the_class_map(self, limits):
        plot = UpperLimit1DPlot(limits)
        assert dict(plot.column_map) == UpperLimit1DPlot.COLUMN_MAP

    def test_a_subclass_renaming_one_column_keeps_the_rest(self, limits):
        """A partial COLUMN_MAP is an override, not a replacement; COLOR_MAP
        and LABEL_MAP follow the same contract."""
        class Renamed(UpperLimit1DPlot):
            COLUMN_MAP = {'observed': 'obs_alt'}

        plot = Renamed(self._renamed(limits, obs='obs_alt'))
        assert dict(plot.column_map) == {
            'observed': 'obs_alt', 'expected': '0',
            '1sigma': ('-1', '1'), '2sigma': ('-2', '2'),
        }
        plot.draw()  # the columns the subclass did not restate still resolve

    def test_the_ctor_option_wins_over_the_class_map(self, limits):
        plot = UpperLimit1DPlot(self._renamed(limits, obs='obs_alt'),
                                column_map={'observed': 'obs_alt'})
        assert plot.column_map['observed'] == 'obs_alt'
        assert plot.column_map['expected'] == '0'
        plot.draw()

    def test_the_ctor_option_wins_over_a_subclass_map(self, limits):
        class Renamed(UpperLimit1DPlot):
            COLUMN_MAP = {'observed': 'obs_alt'}

        plot = Renamed(self._renamed(limits, obs='obs_final'),
                       column_map={'observed': 'obs_final'})
        assert plot.column_map['observed'] == 'obs_final'
        plot.draw()

    def test_the_class_map_is_not_mutated(self, limits):
        before = dict(UpperLimit1DPlot.COLUMN_MAP)
        UpperLimit1DPlot(self._renamed(limits, obs='obs_alt'),
                         column_map={'observed': 'obs_alt'}).draw()
        assert UpperLimit1DPlot.COLUMN_MAP == before


class TestStandardIntake:
    """The frame reads through the standard dataset surface (SINGLE format):
    the ctor's `data` loads via load_data and the draw reads via get_dataset,
    with the single-frame render unchanged."""

    def test_the_frame_is_the_single_dataset(self, limits):
        plot = UpperLimit1DPlot(limits)
        assert plot.get_dataset(copy=False) is limits

    def test_load_data_replaces_the_rows(self, limits):
        plot = UpperLimit1DPlot(limits)
        plot.draw()
        plot.load_data(limits.iloc[:2])
        ax = plot.draw()
        ticks = [t.get_text() for t in ax.get_yticklabels()]
        assert ticks == ['bbyy', 'bbtautau']

    def test_the_default_render_parity_pin(self, limits):
        """The single-frame render: one marker line and one band per row and
        drawn column, the canonical legend, and row names as tick labels."""
        import matplotlib.colors as mcolors
        ax = UpperLimit1DPlot(limits).draw()
        marker_lines = [line for line in ax.lines if line.get_markevery() == [1]]
        bands = [coll for coll in ax.collections
                 if 'Poly' in type(coll).__name__]
        assert len(marker_lines) == 6      # observed + expected, three rows
        assert len(bands) == 6             # 1sigma + 2sigma, three rows
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            'Observed limit (95% CL)', 'Expected limit (95% CL)',
            r'Expected limit $\pm 1\sigma$', r'Expected limit $\pm 2\sigma$']
        assert [t.get_text() for t in ax.get_yticklabels()] == [
            'bbyy', 'bbtautau', 'bbbb']
        faces = {mcolors.to_hex(color)
                 for coll in bands for color in coll.get_facecolor()}
        assert len(faces) == 2             # the 1sigma / 2sigma band colors


class TestLegendOrder:
    """The default legend follows the canonical LEGEND_ORDER (reference-limit
    artists trail); the `columns` argument selects which objects to draw, not
    their legend order, and a `legend_order` option overrides it verbatim."""

    OBSERVED = 'Observed limit (95% CL)'
    EXPECTED = 'Expected limit (95% CL)'
    ONE_SIGMA = r'Expected limit $\pm 1\sigma$'
    TWO_SIGMA = r'Expected limit $\pm 2\sigma$'

    @pytest.fixture(autouse=True)
    def _close(self):
        yield
        import matplotlib.pyplot as plt
        plt.close('all')

    @staticmethod
    def _labels(ax):
        return [text.get_text() for text in ax.get_legend().get_texts()]

    def test_the_attribute_is_the_key_order(self):
        assert UpperLimit1DPlot.LEGEND_ORDER == ('observed', 'expected', '1sigma', '2sigma')

    def test_default_is_canonical(self, limits):
        labels = self._labels(UpperLimit1DPlot(limits).draw())
        assert labels == [self.OBSERVED, self.EXPECTED, self.ONE_SIGMA, self.TWO_SIGMA]

    def test_columns_select_not_order(self, limits):
        # a reordered `columns` selects the same four objects; the legend follows
        # LEGEND_ORDER, not the columns order (reorder via legend_order instead)
        labels = self._labels(UpperLimit1DPlot(limits).draw(
            columns=('2sigma', '1sigma', 'expected', 'observed')))
        assert labels == [self.OBSERVED, self.EXPECTED, self.ONE_SIGMA, self.TWO_SIGMA]

    def test_a_subset_is_pruned_in_canonical_order(self, limits):
        labels = self._labels(UpperLimit1DPlot(limits).draw(columns=('1sigma', 'observed')))
        assert labels == [self.OBSERVED, self.ONE_SIGMA]

    def test_a_reference_limit_trails(self, limits):
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.2, label='SM')
        labels = self._labels(plot.draw())
        assert labels == [self.OBSERVED, self.EXPECTED, self.ONE_SIGMA, self.TWO_SIGMA, 'SM']

    def test_legend_order_overrides_verbatim(self, limits):
        labels = self._labels(UpperLimit1DPlot(limits).draw(
            legend_order=['2sigma', 'observed']))
        assert labels == [self.TWO_SIGMA, self.OBSERVED]
