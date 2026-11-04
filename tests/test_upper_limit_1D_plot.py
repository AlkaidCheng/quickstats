"""Tests for UpperLimit1DPlot: its styling channels, row and column roles,
reference limits, value columns and legend order."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from matplotlib.transforms import BlendedGenericTransform, IdentityTransform

from quickstats.plots import UpperLimit1DPlot


#: the legend the default draw produces, in its canonical order
STANDARD_LEGEND = ['Observed limit (95% CL)', 'Expected limit (95% CL)',
                   r'Expected limit $\pm 1\sigma$',
                   r'Expected limit $\pm 2\sigma$']


@pytest.fixture
def limits():
    """Benchmark-indexed limits in the class's default column layout."""
    return pd.DataFrame(
        {"obs": [1.0, 2.0, 1.5], "0": [1.1, 1.8, 1.4],
         "-1": [0.8, 1.3, 1.0], "1": [1.5, 2.5, 1.9],
         "-2": [0.6, 1.0, 0.8], "2": [2.0, 3.2, 2.4]},
        index=["bbyy", "bbtautau", "bbbb"],
    )


def _rows(index):
    """A limit frame carrying the given rows, in the default column layout."""
    n = len(index)
    return pd.DataFrame(
        {'obs': np.linspace(1, 2, n), '0': np.linspace(1, 2, n),
         '-1': np.linspace(.5, 1, n), '1': np.linspace(1.5, 2.5, n),
         '-2': np.linspace(.2, .7, n), '2': np.linspace(1.8, 2.8, n)},
        index=index)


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


class TestTextAndHlineAreOverridable:
    """Every draw site takes its literal as a default, not a fixed argument."""

    @pytest.mark.parametrize('options, transform', [
        pytest.param({}, BlendedGenericTransform, id='default'),
        pytest.param({'styles': {'text': {'transform': None}}},
                     IdentityTransform, id='styles'),
        pytest.param({'styles_map': {'header': {'text': {'transform': None}}}},
                     IdentityTransform, id='styles-map'),
    ])
    def test_the_text_transform_is_a_default_not_a_literal(
            self, limits, options, transform):
        """The value-column and header text sites take their transform as a
        default, so a user transform lands instead of colliding with it."""
        ax = UpperLimit1DPlot(limits, **options).draw()
        assert ax.texts
        assert {type(text.get_transform()) for text in ax.texts} == {transform}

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


class TestAddReferenceLimit:
    """A reference limit draws a vertical line across every row, with an
    optional uncertainty band and independently optional style arguments."""

    @pytest.mark.parametrize('uncertainty, styles', [
        pytest.param({}, {}, id='no-uncertainty'),
        pytest.param({'xerrlo': 0.7, 'xerrhi': 1.4}, {}, id='no-styles'),
        pytest.param({'xerrlo': 0.7, 'xerrhi': 1.4},
                     {'plot_styles': {'color': 'red'}}, id='plot-styles'),
        pytest.param({'xerrlo': 0.7, 'xerrhi': 1.4},
                     {'fill_styles': {'alpha': 0.2}}, id='fill-styles'),
        pytest.param({'xerrlo': 0.7, 'xerrhi': 1.4},
                     {'plot_styles': {'color': 'red'},
                      'fill_styles': {'alpha': 0.2}}, id='both-styles'),
    ])
    def test_the_style_arguments_are_independently_optional(
            self, limits, uncertainty, styles):
        """The line is drawn at the reference value under every combination."""
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.0, label='SM', name='sm', **uncertainty, **styles)
        ax = plot.draw()
        line = next(line for line in ax.lines if line.get_label() == 'SM')
        assert list(line.get_xdata()) == [1.0, 1.0]

    def test_the_band_edges_are_absolute_positions(self, limits):
        """xerrlo/xerrhi are the band's edges, not offsets from the value, and
        the band spans every row."""
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.0, xerrlo=0.7, xerrhi=1.4, label='SM', name='sm')
        ax = plot.draw()
        band = next(coll for coll in ax.collections if coll.get_label() == 'SM')
        vertices = band.get_paths()[0].vertices
        assert (vertices[:, 0].min(), vertices[:, 0].max()) == (0.7, 1.4)
        assert (vertices[:, 1].min(), vertices[:, 1].max()) == (0.0, 3.0)

    def test_no_uncertainty_draws_no_band(self, limits):
        """Without an uncertainty the reference limit is the line alone."""
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.0, label='SM', name='sm')
        ax = plot.draw()
        assert [coll for coll in ax.collections if coll.get_label() == 'SM'] == []

    def test_supplied_styles_reach_the_artist(self, limits):
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.0, xerrlo=0.1, xerrhi=0.1, label='SM',
                                 name='sm', plot_styles={'linewidth': 4})
        ax = plot.draw()
        assert any(line.get_linewidth() == 4 for line in ax.lines)

    def test_reset_reference_limits_drops_them(self, limits):
        """A reset takes the reference line and its legend entry back out."""
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.2, label='SM', name='sm')
        assert 'SM' in [t.get_text() for t in plot.draw().get_legend().get_texts()]
        plot.reset_reference_limits()
        ax = plot.draw()
        assert [t.get_text() for t in ax.get_legend().get_texts()] == STANDARD_LEGEND
        assert [line for line in ax.lines if line.get_label() == 'SM'] == []

    def test_reset_reference_limits_releases_the_name(self):
        """The reset releases the name the reference limit was registered
        under, so a later draw may use it for a row of that name."""
        plot = UpperLimit1DPlot(_rows(['ref', 'chanB']))
        plot.add_reference_limit(1.2, label='SM', name='ref')
        plot.reset_reference_limits()
        assert [t.get_text() for t in plot.draw().get_yticklabels()] == ['ref', 'chanB']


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

    @pytest.mark.parametrize('label_map, legend_label, header', [
        pytest.param({}, 'Observed limit (95% CL)', 'Obs.', id='defaults'),
        pytest.param({'observed': 'My observed', 'header.observed': 'O.'},
                     'My observed', 'O.', id='both-overridden'),
    ])
    def test_a_column_carries_a_legend_label_and_a_header(
            self, limits, label_map, legend_label, header):
        """A column's legend label and its header are separate entries: the
        bare key names the legend, the `header.` domain names the header."""
        ax = UpperLimit1DPlot(limits, label_map=label_map).draw()
        assert legend_label in [t.get_text() for t in ax.get_legend().get_texts()]
        assert any(t.get_text() == header for t in ax.texts)


class TestRowAndColumnRoles:
    """A row and a column are both looked up whole in the label map, so one
    name meaning both would resolve the column's label for the row."""

    _limits = staticmethod(_rows)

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

    # Lifetimes.

    def test_a_column_is_persistent(self):
        plot = UpperLimit1DPlot(self._limits(['chanA']))
        plot.draw()
        assert plot._name_roles['expected'] == ('column', False)

    def test_a_draw_binds_its_rows_until_the_next_draw(self):
        plot = UpperLimit1DPlot(self._limits(['chanA', 'chanB']))
        plot.draw(targets=['chanA'])
        with pytest.raises(ValueError, match='one role'):
            plot.add_text('text', 0.5, 0.5, name='chanA')
        plot.draw(targets=['chanB'])
        plot.add_text('text', 0.5, 0.5, name='chanA')
        assert 'chanA' in plot.artists

    def test_a_redraw_rebinds_the_rows(self):
        plot = UpperLimit1DPlot(self._limits(['chanA']))
        plot.draw()
        plot.draw()
        assert self._ticks(plot) == ['chanA']


class TestRowTickLabels:
    """A row is a name, never a domain: its tick label is looked up whole in
    the label map, and falls back to the name itself."""

    @pytest.mark.parametrize('index, label_map, ticks', [
        pytest.param(['bbyy', 'bbtautau'], {}, ['bbyy', 'bbtautau'], id='ordinary'),
        pytest.param(['125.09', '250.09'], {}, ['125.09', '250.09'], id='numeric'),
        pytest.param(['125.09'], {'125.09': r'$m_H = 125.09$'},
                     [r'$m_H = 125.09$'], id='numeric-mapped'),
        pytest.param(['125.09', '250.09'], {'09': 'SHARED SUFFIX'},
                     ['125.09', '250.09'], id='shared-decimal-suffix'),
        pytest.param(['chanA'], {'chanA': 'Channel A'}, ['Channel A'], id='mapped'),
    ])
    def test_the_tick_labels_resolve_by_row_name(self, index, label_map, ticks):
        plot = UpperLimit1DPlot(_rows(index), label_map=label_map)
        plot.draw()
        assert [t.get_text() for t in plot.axes[0].get_yticklabels()] == ticks


class TestColumnMapComposition:
    """COLUMN_MAP composes like its sibling maps: merged up the MRO, then
    overridden by the constructor option."""

    @staticmethod
    def _renamed(limits, **renames):
        return limits.rename(columns=renames)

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

    def test_the_ctor_option_wins_over_a_subclass_map(self, limits):
        class Renamed(UpperLimit1DPlot):
            COLUMN_MAP = {'observed': 'obs_alt'}

        plot = Renamed(self._renamed(limits, obs='obs_final'),
                       column_map={'observed': 'obs_final'})
        assert plot.column_map['observed'] == 'obs_final'
        plot.draw()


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


class TestValueColumns:
    """The drawn limits are printed beside the axes, one column per selected
    limit, headed by the column's header label."""

    def test_the_value_columns_print_their_rows(self, limits):
        """The default draw prints the observed and expected columns, headers
        included, in row order."""
        ax = UpperLimit1DPlot(limits).draw()
        assert [t.get_text() for t in ax.texts] == [
            '1.00', 'Obs.', '1.10', 'Exp.', '2.00', '1.80', '1.50', '1.40']

    def test_a_selection_prints_one_column_in_its_format(self, limits):
        """`value_columns` selects the columns printed and `value_fmt` their
        format."""
        ax = UpperLimit1DPlot(limits).draw(value_columns=('expected',),
                                           value_fmt='{value:.1f}')
        assert [t.get_text() for t in ax.texts] == ['1.1', 'Exp.', '1.8', '1.4']

    def test_no_value_columns_prints_nothing(self, limits):
        """An empty selection prints neither values nor headers."""
        assert list(UpperLimit1DPlot(limits).draw(value_columns=()).texts) == []

    @pytest.mark.parametrize('value_width, positions', [
        pytest.param(0.15, [0.775, 0.925], id='default'),
        pytest.param(0.3, [0.55, 0.85], id='wide'),
    ])
    def test_the_value_width_sets_the_column_positions(
            self, limits, value_width, positions):
        """`value_width` is the width of one column in axes fractions, and it
        places the columns against the right edge."""
        ax = UpperLimit1DPlot(limits).draw(value_width=value_width)
        assert sorted({round(t.get_position()[0], 4) for t in ax.texts}) == positions


class TestAxisScale:
    """`logx` sets the scale of the limit axis."""

    @pytest.mark.parametrize('logx, scale', [(False, 'linear'), (True, 'log')])
    def test_logx_sets_the_x_axis_scale(self, limits, logx, scale):
        assert UpperLimit1DPlot(limits).draw(logx=logx).get_xscale() == scale


class TestLegendOrder:
    """The default legend follows the canonical LEGEND_ORDER (reference-limit
    artists trail); the `columns` argument selects which objects to draw, not
    their legend order, and a `legend_order` option overrides it verbatim."""

    OBSERVED, EXPECTED, ONE_SIGMA, TWO_SIGMA = STANDARD_LEGEND

    @pytest.fixture(autouse=True)
    def _close(self):
        yield
        import matplotlib.pyplot as plt
        plt.close('all')

    @staticmethod
    def _labels(ax):
        return [text.get_text() for text in ax.get_legend().get_texts()]

    @pytest.mark.parametrize('columns, labels', [
        pytest.param(None, STANDARD_LEGEND, id='default'),
        pytest.param(('2sigma', '1sigma', 'expected', 'observed'),
                     STANDARD_LEGEND, id='reordered'),
        pytest.param(('1sigma', 'observed'), [OBSERVED, ONE_SIGMA], id='subset'),
    ])
    def test_the_columns_select_but_do_not_order(self, limits, columns, labels):
        """`columns` selects the objects drawn; the legend keeps the canonical
        order and drops the keys that were not drawn."""
        options = {} if columns is None else {'columns': columns}
        assert self._labels(UpperLimit1DPlot(limits).draw(**options)) == labels

    def test_a_reference_limit_trails(self, limits):
        plot = UpperLimit1DPlot(limits)
        plot.add_reference_limit(1.2, label='SM')
        labels = self._labels(plot.draw())
        assert labels == [self.OBSERVED, self.EXPECTED, self.ONE_SIGMA, self.TWO_SIGMA, 'SM']

    def test_legend_order_overrides_verbatim(self, limits):
        labels = self._labels(UpperLimit1DPlot(limits).draw(
            legend_order=['2sigma', 'observed']))
        assert labels == [self.TWO_SIGMA, self.OBSERVED]
