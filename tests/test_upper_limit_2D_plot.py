"""Tests for UpperLimit2DPlot's dataset-scoped band styling."""
import re

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Annotation

from quickstats.plots import UpperLimit2DPlot
from quickstats.plots.artists import ErrorBand, GLOBAL_BASE
from quickstats.plots.limit_schema import DEFAULT_LIMIT_COLUMN_MAP


def make_limits(n=9, offset=0.0):
    x = np.linspace(1, 5, n)
    return pd.DataFrame({'m': x, '-2': x - 2 + offset, '-1': x - 1 + offset,
                         '0': x + offset, '1': x + 1 + offset,
                         '2': x + 2 + offset, 'obs': x + 0.5 + offset})


@pytest.fixture
def limits():
    return make_limits()


def band_by_label(plot, label):
    for collection in plot.axes[0].collections:
        if collection.get_label() == label:
            return collection
    raise AssertionError(f'no band labelled {label!r}')


ONE_SIGMA = r'Expected limit $\pm 1\sigma$'
TWO_SIGMA = r'Expected limit $\pm 2\sigma$'


class TestSingleDataset:

    def test_bands_take_no_hatch(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.draw('m')
        assert band_by_label(plot, ONE_SIGMA).get_hatch() is None

    def test_band_key_styles_the_band(self, limits):
        # the un-scoped key reaches the band of a lone dataset
        plot = UpperLimit2DPlot(
            limits, styles={'1sigma.fill_between': {'hatch': 'oo'}})
        plot.draw('m')
        assert band_by_label(plot, ONE_SIGMA).get_hatch() == 'oo'
        assert band_by_label(plot, TWO_SIGMA).get_hatch() is None

    def test_base_entry_styles_every_band(self, limits):
        plot = UpperLimit2DPlot(limits, styles={'fill_between': {'hatch': 'xx'}})
        plot.draw('m')
        assert band_by_label(plot, ONE_SIGMA).get_hatch() == 'xx'
        assert band_by_label(plot, TWO_SIGMA).get_hatch() == 'xx'

    def test_color_map_sets_the_facecolor(self, limits):
        plot = UpperLimit2DPlot(limits, color_map={'2sigma': 'red'})
        plot.draw('m')
        facecolor = band_by_label(plot, TWO_SIGMA).get_facecolor()[0]
        assert tuple(facecolor[:3]) == (1.0, 0.0, 0.0)


class TestDatasetMapping:
    """Dict-form data maps dataset names to frames: each key is its
    dataset's styling domain and draw(datasets=...) selects and orders."""

    @pytest.fixture
    def plot(self, limits):
        return UpperLimit2DPlot({'nominal': limits,
                                 'run2': make_limits(offset=1.5)})

    def test_legend_keys_are_dataset_scoped(self, plot):
        plot.draw('m', datasets=['nominal', 'run2'])
        assert 'nominal.expected' in plot.handles
        assert 'run2.expected' in plot.handles

    def test_a_subset_draws_only_named_datasets(self, plot):
        plot.draw('m', datasets=['run2'])
        assert 'run2.expected' in plot.handles
        assert 'nominal.expected' not in plot.handles

    def test_dataset_scoped_key_styles_one_band(self, plot):
        plot.styles_map['run2.1sigma'] = {'fill_between': {'hatch': 'oo'}}
        plot.draw('m', datasets=['nominal', 'run2'])
        hatches = [c.get_hatch() for c in plot.axes[0].collections]
        assert hatches.count('oo') == 1

    def test_band_key_reaches_every_dataset(self, limits):
        # a bare '<key>' entry addresses that band under every dataset
        # scope: the cascade visits it as the suffix of '<dataset>.<key>'
        plot = UpperLimit2DPlot(
            {'a': limits, 'b': make_limits(offset=1.5)},
            styles={'1sigma.fill_between': {'linewidth': 3}})
        plot.draw('m', datasets=['a', 'b'])
        widths = [c.get_linewidth()[0] for c in plot.axes[0].collections
                  if c.get_label() == ONE_SIGMA]
        assert widths == [3.0, 3.0]

    def test_scoped_color_overrides_the_standard_one(self, plot):
        plot.color_map['run2.2sigma'] = 'purple'
        plot.draw('m', datasets=['nominal', 'run2'])
        facecolors = [tuple(c.get_facecolor()[0][:3])
                      for c in plot.axes[0].collections
                      if c.get_label() == TWO_SIGMA]
        assert len(set(facecolors)) == 2

    def test_datasets_share_the_standard_colors_by_default(self, plot):
        plot.draw('m', datasets=['nominal', 'run2'])
        facecolors = [tuple(c.get_facecolor()[0][:3])
                      for c in plot.axes[0].collections
                      if c.get_label() == TWO_SIGMA]
        assert len(facecolors) == 2 and len(set(facecolors)) == 1

    def test_a_scoped_label_names_one_dataset(self, plot):
        plot.label_map['run2.expected'] = 'Run 2 expected'
        plot.draw('m', datasets=['nominal', 'run2'])
        _, labels = plot.get_legend_handles_labels()
        assert 'Run 2 expected' in labels
        assert 'Expected limit (95% CL)' in labels

    @pytest.mark.parametrize('order', [['nominal', 'run2'],
                                       ['run2', 'nominal']])
    def test_selection_order_sets_registration_order(self, limits, order):
        plot = UpperLimit2DPlot({'nominal': limits,
                                 'run2': make_limits(offset=1.5)})
        plot.draw('m', datasets=order)
        # the handle keys group by dataset, in the selection order
        grouping = []
        for key in plot.handles:
            dataset = key.split('.')[0]
            if not grouping or grouping[-1] != dataset:
                grouping.append(dataset)
        assert grouping == order

    def test_legend_order_takes_dataset_scoped_names(self, plot):
        plot.label_map['nominal.expected'] = 'Nominal expected'
        plot.label_map['run2.expected'] = 'Run 2 expected'
        plot.draw('m', datasets=['nominal', 'run2'],
                  legend_order=['run2.expected', 'nominal.expected'])
        _, labels = plot.get_legend_handles_labels()
        assert labels == ['Run 2 expected', 'Nominal expected']

    def test_a_single_entry_dict_stays_dataset_scoped(self, limits):
        # a lone named dataset is still a named dataset: its keys carry
        # the dataset scope, never the bare single-frame keys
        plot = UpperLimit2DPlot({'a': limits})
        plot.draw('m', datasets=['a'])
        assert 'a.expected' in plot.handles
        assert 'expected' not in plot.handles


class TestScanValueResolution:
    """The scan values come from the column named per draw: cast to float
    and drawn sorted along it."""

    def test_an_unknown_column_raises_naming_the_known_ones(self, limits):
        plot = UpperLimit2DPlot(limits)
        with pytest.raises(ValueError, match="'nope' not found"):
            plot.draw('nope')

    def test_unsorted_input_draws_sorted_curves(self, limits):
        shuffled = limits.sample(frac=1.0, random_state=1)
        plot = UpperLimit2DPlot(shuffled)
        ax = plot.draw('m')
        xdata = np.asarray(ax.lines[0].get_xdata(), dtype=float)
        assert (np.diff(xdata) > 0).all()

class TestTheoryCurveSpan:
    """The auto-added theory curve spans the drawn datasets' scan range."""

    @staticmethod
    def _frame(x):
        return pd.DataFrame({'m': x, '0': 2.0 / x, '-1': 1.6 / x,
                             '1': 2.4 / x, '-2': 1.2 / x, '2': 2.8 / x,
                             'obs': 2.1 / x})

    @pytest.fixture
    def plot(self):
        return UpperLimit2DPlot(
            {'a': self._frame(np.linspace(1, 3, 5)),
             'b': self._frame(np.linspace(2, 8, 5))},
            theory_func=lambda v: v * 2)

    def test_the_span_is_the_union_of_the_drawn_ranges(self, plot):
        plot.draw('m', datasets=['a', 'b'], draw_theory_curve=True)
        curve = plot._artists['curve']
        assert min(curve.x) == pytest.approx(1.0)
        assert max(curve.x) == pytest.approx(8.0)

    def test_the_span_follows_a_subset_selection(self, plot):
        plot.draw('m', datasets=['a'], draw_theory_curve=True)
        curve = plot._artists['curve']
        assert min(curve.x) == pytest.approx(1.0)
        assert max(curve.x) == pytest.approx(3.0)


class TestDatasetSelection:
    """datasets= is required for dict-form data, refused for a single
    frame; per-dataset draw flags take a value or a {dataset: value} dict."""

    def test_single_frame_refuses_datasets(self, limits):
        with pytest.raises(ValueError, match='single-frame'):
            UpperLimit2DPlot(limits).draw('m', datasets=['a'])

    def test_mapping_requires_datasets(self, limits):
        with pytest.raises(ValueError, match='requires datasets='):
            UpperLimit2DPlot({'a': limits}).draw('m')

    def test_an_unknown_dataset_raises(self, limits):
        with pytest.raises(ValueError, match="unknown dataset"):
            UpperLimit2DPlot({'a': limits}).draw('m', datasets=['b'])

    def test_a_duplicate_selection_raises(self, limits):
        with pytest.raises(ValueError, match='duplicates'):
            UpperLimit2DPlot({'a': limits}).draw('m', datasets=['a', 'a'])

    def test_per_dataset_flags_resolve(self, limits):
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)})
        plot.draw('m', datasets=['a', 'b'], draw_observed={'b': False})
        assert 'a.observed' in plot.handles
        assert 'b.observed' not in plot.handles

    def test_a_flag_naming_an_undrawn_dataset_raises(self, limits):
        plot = UpperLimit2DPlot({'a': limits})
        with pytest.raises(ValueError, match='not drawn'):
            plot.draw('m', datasets=['a'], draw_observed={'b': False})

    def test_a_dict_flag_with_single_frame_raises(self, limits):
        with pytest.raises(ValueError, match='plain value'):
            UpperLimit2DPlot(limits).draw('m', draw_observed={'a': False})

    def test_an_empty_selection_raises(self, limits):
        with pytest.raises(ValueError, match='at least one dataset'):
            UpperLimit2DPlot({'a': limits}).draw('m', datasets=[])

    def test_a_bare_string_selection_raises(self, limits):
        with pytest.raises(TypeError, match='wrap the name'):
            UpperLimit2DPlot({'a': limits}).draw('m', datasets='a')

    def test_a_refused_draw_opens_no_figure(self, limits):
        import matplotlib.pyplot as plt
        open_before = set(plt.get_fignums())
        with pytest.raises(ValueError):
            UpperLimit2DPlot({'a': limits}).draw('m')
        assert set(plt.get_fignums()) == open_before

    def test_a_redraw_with_a_new_selection_drops_the_old_datasets(self, limits):
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)})
        plot.draw('m', datasets=['a', 'b'])
        plot.draw('m', datasets=['b'])
        assert 'b.expected' in plot.handles
        assert not any(key.startswith('a.') for key in plot.handles)

    def test_scale_theory_dict_form_scales_one_dataset(self, limits):
        plot = UpperLimit2DPlot({'a': limits, 'b': limits},
                                theory_func=lambda v: np.full_like(v, 5.0))
        ax = plot.draw('m', datasets=['a', 'b'], scale_theory={'b': True},
                       draw_observed=False, draw_errorband=False)
        tops = sorted(max(line.get_ydata()) for line in ax.lines)
        assert tops[1] == pytest.approx(5 * tops[0])


class TestDatasetNames:
    """Dict keys are registered naming atoms: validated on intake and
    sharing one namespace with the artist names."""

    def test_a_reserved_key_is_rejected(self, limits):
        with pytest.raises(ValueError, match='is reserved'):
            UpperLimit2DPlot({'expected': limits})

    def test_a_dotted_key_is_rejected(self, limits):
        with pytest.raises(ValueError, match='scope separator'):
            UpperLimit2DPlot({'a.b': limits})

    def test_a_dataset_and_curve_may_not_share_a_name(self, limits):
        plot = UpperLimit2DPlot({'run2': limits}, theory_func=lambda v: v * 2)
        x = np.linspace(1, 5, 5)
        with pytest.raises(ValueError, match='both as a'):
            plot.add_curve(x, x * 2, name='run2')


    def test_get_dataset_names_a_dataset(self, limits):
        plot = UpperLimit2DPlot({'a': limits})
        assert plot.get_dataset('a').equals(plot.data['a'])
        with pytest.raises(ValueError, match='named datasets'):
            plot.get_dataset()
        single = UpperLimit2DPlot(limits)
        with pytest.raises(ValueError, match='name=None'):
            single.get_dataset('a')

    def test_get_dataset_returns_a_copy(self, limits):
        plot = UpperLimit2DPlot({'a': limits})
        frame = plot.get_dataset('a')
        frame.iloc[0, 0] = -999.0
        assert plot.data['a'].iloc[0, 0] != -999.0

    def test_get_dataset_rejects_an_unknown_name(self, limits):
        plot = UpperLimit2DPlot({'a': limits})
        with pytest.raises(ValueError, match='unknown dataset'):
            plot.get_dataset('zzz')

    def test_an_empty_dict_is_rejected(self):
        with pytest.raises(ValueError, match='at least one dataset'):
            UpperLimit2DPlot({})

    def test_a_rejected_reload_leaves_the_data_unchanged(self, limits):
        plot = UpperLimit2DPlot({'a': limits})
        with pytest.raises(ValueError, match='at least one dataset'):
            plot.load_data({})
        assert list(plot.data) == ['a']

    def test_a_reload_clashing_with_a_curve_name_rolls_back(self, limits):
        plot = UpperLimit2DPlot({'a': limits}, theory_func=lambda v: v * 2)
        x = np.linspace(1, 5, 5)
        plot.add_curve(x, x * 2, name='run2')
        with pytest.raises(ValueError, match='both as a'):
            plot.load_data({'run2': limits})
        assert list(plot.data) == ['a']


class TestArtistBaseStyles:
    """One parameter says what an artist's own styles merge onto: the global
    entry, another domain's entry in its place, or nothing."""

    @pytest.fixture
    def plot(self, limits):
        return UpperLimit2DPlot(limits, theory_func=lambda v: v * 2)

    def test_the_default_is_the_global_entry(self, plot):
        artist = ErrorBand(x=[1., 2.], y=[1., 2.])
        assert artist.base_domain is GLOBAL_BASE
        assert artist.select_base_styles(plot.styles_map, 'plot')[0] == \
            plot.styles['plot']

    def test_a_named_base_stands_in_for_the_global_one(self, plot):
        artist = ErrorBand(x=[1., 2.], y=[1., 2.], base_domain='curve')
        assert artist.select_base_styles(plot.styles_map, 'plot')[0] == \
            plot.styles_map.get('curve')['plot']

    def test_no_base_leaves_the_styles_alone(self, plot):
        # nothing to merge onto: the artist's own styles are all there is
        artist = ErrorBand(x=[1., 2.], y=[1., 2.], base_domain=None)
        assert artist.select_base_styles(plot.styles_map, 'plot') == ()

    def test_no_base_still_reads_the_instance_entry(self, plot):
        # the artist's own name always addresses it; only the base is refused
        plot.styles_map['run2'] = {'plot': {'color': 'blue'}}
        artist = ErrorBand(x=[1., 2.], y=[1., 2.], base_domain=None)
        assert artist.select_base_styles(plot.styles_map, 'plot', domain='run2') \
            == ({'color': 'blue'},)

    def test_the_instance_entry_layers_over_the_base(self, plot):
        artist = ErrorBand(x=[1., 2.], y=[1., 2.], base_domain='curve')
        plot.styles_map['run2'] = {'plot': {'color': 'blue'}}
        base, instance = artist.select_base_styles(
            plot.styles_map, 'plot', domain='run2')
        assert base == {'color': 'darkred'}
        assert instance == {'color': 'blue'}


class TestReservedVocabulary:
    """A curve's or highlight's name becomes its own styles domain, so a name
    spelling a word the class leads a key with takes that key's entries."""

    @pytest.fixture
    def plot(self, limits):
        return UpperLimit2DPlot(limits, theory_func=lambda v: v * 2)

    X = np.linspace(1, 5, 5)

    @pytest.mark.parametrize(
        'name', ['expected', 'observed', '1sigma', '2sigma'])
    def test_a_name_spelling_the_vocabulary_is_rejected(self, plot, name):
        with pytest.raises(ValueError, match='is reserved'):
            plot.add_curve(self.X, self.X * 2, name=name)

    @pytest.mark.parametrize(
        'name', ['expected', 'observed', '1sigma', '2sigma'])
    def test_a_highlight_name_is_rejected_too(self, plot, name):
        with pytest.raises(ValueError, match='is reserved'):
            plot.add_highlight(2.0, 3.0, name=name)

    def test_an_ordinary_name_is_accepted(self, plot):
        plot.add_curve(self.X, self.X * 2, name='run2')
        assert 'run2' in plot._artists

    def test_the_class_defaults_are_not_reserved(self, plot):
        # 'curve' and 'highlight' are each an artist kind AND the default name
        # of that artist, so reserving either would reject the class's own call
        plot.add_curve(self.X, self.X * 2)
        plot.add_highlight(2.0, 3.0)
        assert list(plot._artists) == ['curve', 'highlight']


class TestOffsetErrorBands:
    """add_curve and the theory 4-tuple accept offsets from the curve as an
    alternative to the default absolute band-edge positions."""

    X = np.linspace(1, 5, 5)
    FILL = {'facecolor': '#123456'}

    @staticmethod
    def _band_y(plot):
        import matplotlib.colors as mcolors
        for collection in plot.axes[0].collections:
            facecolors = collection.get_facecolor()
            if len(facecolors) and mcolors.to_hex(facecolors[0]) == '#123456':
                return collection.get_paths()[0].vertices[:, 1]
        raise AssertionError('no curve band with the probe facecolor')

    def test_add_curve_band_edges_are_absolute_by_default(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_curve(self.X, self.X, yerrlo=self.X - 1.0, yerrhi=self.X + 1.0,
                       fill_styles=self.FILL)
        plot.draw('m')
        ys = self._band_y(plot)
        assert ys.min() == pytest.approx(self.X.min() - 1.0)
        assert ys.max() == pytest.approx(self.X.max() + 1.0)

    def test_add_curve_offset_band_sits_around_the_curve(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_curve(self.X, self.X, yerrlo=np.full(5, 0.25),
                       yerrhi=np.full(5, 0.5), offset_error=True,
                       fill_styles=self.FILL)
        plot.draw('m')
        ys = self._band_y(plot)
        assert ys.min() == pytest.approx(self.X.min() - 0.25)
        assert ys.max() == pytest.approx(self.X.max() + 0.5)

    def test_theory_band_honours_the_stored_offset_mode(self, limits):
        plot = UpperLimit2DPlot(
            limits, styles={'curve.fill_between': {'facecolor': '#123456'}})
        plot.set_theory_function(
            lambda x: (x, x, np.full_like(x, 0.25), np.full_like(x, 0.5)),
            offset_error=True,
        )
        plot.draw('m', draw_theory_curve=True)
        ys = self._band_y(plot)
        assert ys.min() == pytest.approx(self.X.min() - 0.25)
        assert ys.max() == pytest.approx(self.X.max() + 0.5)


class TestTheDefectsTheRejectionCloses:

    @pytest.fixture
    def plot(self, limits):
        return UpperLimit2DPlot(limits, theory_func=lambda v: v * 2)

    X = np.linspace(1, 5, 5)

    def test_a_curve_named_after_a_limit_line_took_its_styles(self, plot):
        # the curve resolved 'observed.plot' (black, solid, lw 1) and the
        # observed limit's label, instead of its own darkpink band colour
        styles = plot.get_target_styles('plot', 'observed')
        assert styles['label'] == 'Observed limit (95% CL)'
        assert styles['color'] == 'k'
        neutral = plot.get_target_styles('plot', 'run2')
        assert 'label' not in neutral and 'color' not in neutral


class TestHatching:
    """The bands draw unhatched unless a dataset-scoped styles entry says
    otherwise."""

    def test_the_bands_draw_unhatched_by_default(self, limits):
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)})
        plot.draw('m', datasets=['a', 'b'])
        assert all(c.get_hatch() is None for c in plot.axes[0].collections)

    def test_a_dataset_scoped_hatch_reaches_one_dataset(self, limits):
        plot = UpperLimit2DPlot(
            {'a': limits, 'b': make_limits(offset=1.5)},
            styles={'b.1sigma.fill_between': {'hatch': '///'}})
        plot.draw('m', datasets=['a', 'b'])
        hatches = [c.get_hatch() for c in plot.axes[0].collections]
        assert hatches.count('///') == 1



class TestNoMutation:

    def test_the_class_styles_survive_a_draw(self, limits):
        before = UpperLimit2DPlot.STYLES['fill_between'].copy()
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)})
        plot.draw('m', datasets=['a', 'b'])
        plot.draw('m', datasets=['a', 'b'])
        assert UpperLimit2DPlot.STYLES['fill_between'] == before

    def test_the_class_color_map_survives_a_draw(self, limits):
        before = dict(UpperLimit2DPlot.COLOR_MAP)
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)},
                                color_map={'b.2sigma': 'purple'})
        plot.draw('m', datasets=['a', 'b'])
        assert dict(UpperLimit2DPlot.COLOR_MAP) == before


class TestStyleCollisions:

    @pytest.mark.parametrize('key', ['hatch', 'alpha', 'facecolor', 'label'])
    def test_a_derived_key_in_user_styles_does_not_collide(self, limits, key):
        value = {'hatch': 'oo', 'alpha': 0.4, 'facecolor': 'red',
                 'label': 'mine'}[key]
        plot = UpperLimit2DPlot({'a': limits, 'b': make_limits(offset=1.5)},
                                styles={'fill_between': {key: value}})
        plot.draw('m', datasets=['a', 'b'])

    def test_a_user_annotate_xycoords_does_not_collide_and_wins(self, limits):
        plot = UpperLimit2DPlot(limits,
                                styles={'annotate': {'xycoords': 'data'}})
        ax = plot.draw('m', xlabel='x', draw_interval=True)
        annotations = [t for t in ax.texts if isinstance(t, Annotation)]
        assert annotations
        assert all(a.xycoords == 'data' for a in annotations)

    def test_the_constraint_defaults_to_axes_fraction(self, limits):
        plot = UpperLimit2DPlot(limits)
        ax = plot.draw('m', xlabel='x', draw_interval=True)
        annotations = [t for t in ax.texts if isinstance(t, Annotation)]
        assert annotations
        assert all(a.xycoords == 'axes fraction' for a in annotations)


class TestColumnMap:
    """The data column each standard key is read from is declared once in
    limit_schema and overridable per key through column_map, as in the other
    limit plots."""

    # every column renamed, and the map that names them back
    RENAMES = {'-2': 'lo95', '-1': 'lo68', '0': 'med',
               '1': 'hi68', '2': 'hi95', 'obs': 'data'}
    COLUMN_MAP = {'expected': 'med', 'observed': 'data',
                  '1sigma': ('lo68', 'hi68'), '2sigma': ('lo95', 'hi95')}

    def test_the_default_is_the_shared_declaration(self, limits):
        plot = UpperLimit2DPlot(limits)
        assert dict(plot.column_map) == dict(DEFAULT_LIMIT_COLUMN_MAP)

    @staticmethod
    def _line_ys(ax):
        return sorted(tuple(np.round(line.get_ydata(), 9)) for line in ax.lines)

    def test_a_renamed_frame_draws_identically(self, limits):
        """The mapped columns are read: a fully renamed frame renders the same
        limit lines as the default-named one. The y-values are captured off
        each returned axes before the next draw, since a later draw resets the
        shared figure state."""
        default_ax = UpperLimit2DPlot(limits).draw('m',
            draw_errorband=True, draw_observed=True, draw_expected=True)
        default_ys = self._line_ys(default_ax)
        renamed_ax = UpperLimit2DPlot(
            limits.rename(columns=self.RENAMES), column_map=self.COLUMN_MAP).draw('m',
            draw_errorband=True, draw_observed=True, draw_expected=True)
        assert self._line_ys(renamed_ax) == default_ys

    def test_a_partial_override_keeps_the_rest(self):
        frame = make_limits().rename(columns={'obs': 'data'})
        plot = UpperLimit2DPlot(frame, column_map={'observed': 'data'})
        assert plot.column_map['observed'] == 'data'
        assert plot.column_map['expected'] == '0'          # default kept
        plot.draw('m', draw_observed=True, draw_expected=True, draw_errorband=True)

    def test_the_band_reads_the_mapped_columns(self, limits):
        """A renamed 1sigma band spans the mapped lower/upper columns."""
        renamed = UpperLimit2DPlot(limits.rename(columns=self.RENAMES),
                                   column_map=self.COLUMN_MAP)
        renamed.draw('m', draw_errorband=True)
        band_ys = band_by_label(renamed, ONE_SIGMA).get_paths()[0].vertices[:, 1]
        assert np.isclose(band_ys.min(), limits['-1'].min())
        assert np.isclose(band_ys.max(), limits['1'].max())

    def test_the_shared_declaration_is_not_mutated(self, limits):
        before = dict(DEFAULT_LIMIT_COLUMN_MAP)
        plot = UpperLimit2DPlot(limits.rename(columns=self.RENAMES),
                                column_map=self.COLUMN_MAP)
        plot.draw('m', draw_errorband=True, draw_observed=True, draw_expected=True)
        plot.column_map['expected'] = 'mutated'     # an instance edit stays local
        assert dict(DEFAULT_LIMIT_COLUMN_MAP) == before


class TestIntervalAnnotation:
    """The allowed-interval annotation survives a limit curve crossing the
    theory line exactly at a sampled point of the interpolation grid."""

    @staticmethod
    def _draw(offset):
        x = np.linspace(0.5, 5, 9)
        frame = pd.DataFrame(
            {'m': x, '-2': x - 0.2 + offset, '-1': x - 0.1 + offset,
             '0': x + offset, '1': x + 0.1 + offset, '2': x + 0.2 + offset,
             'obs': x + 0.037 + offset})
        plot = UpperLimit2DPlot(frame, analysis_label_options=None)
        return plot.draw('m', draw_interval=True)

    def test_an_exact_grid_crossing_draws(self):
        # the expected curve y = x meets the unit theory line at x = 1.0,
        # a node of the interpolation grid
        ax = self._draw(offset=0.0)
        texts = [text.get_text() for text in ax.texts]
        assert any('Expected' in text and '1.00' in text for text in texts)

    def test_an_off_grid_crossing_still_draws(self):
        ax = self._draw(offset=0.037)
        assert any('Expected' in text.get_text() for text in ax.texts)


class TestConstructorSurface:

    def test_standard_options_accepted(self, limits):
        plot = UpperLimit2DPlot(
            limits, template={'label_map': {'from_template': 'Templated'}})
        assert plot.label_map['from_template'] == 'Templated'

    def test_styles_map_option_reaches_the_band(self, limits):
        plot = UpperLimit2DPlot(
            limits, styles_map={'1sigma': {'fill_between': {'hatch': 'oo'}}})
        plot.draw('m')
        assert band_by_label(plot, ONE_SIGMA).get_hatch() == 'oo'
def make_crossing_limits():
    """Limit curves crossing the mu=1 theory line between grid samples."""
    x = np.linspace(0.5, 5, 10)
    return pd.DataFrame({'m': x, '0': 2.03 / x, '-1': 1.6 / x, '1': 2.4 / x,
                         '-2': 1.2 / x, '2': 2.8 / x, 'obs': 2.13 / x})


class TestIntervalOptions:
    """The interval annotation options merge over the class defaults, so a
    partial override keeps the remaining options."""

    def test_the_default_annotation_is_unchanged(self):
        plot = UpperLimit2DPlot(make_crossing_limits(),
                                analysis_label_options=None)
        ax = plot.draw('m', xlabel='m', draw_interval=True)
        texts = [t.get_text() for t in ax.texts]
        assert 'Expected: m$\\in [N.A., 2.04]$' in texts
        assert 'Observed: m$\\in [N.A., 2.15]$' in texts

    def test_the_decimal_precision_lives_in_the_template(self):
        # the bounds are raw floats: a label-map template sets the precision
        plot = UpperLimit2DPlot(
            make_crossing_limits(), analysis_label_options=None,
            label_map={'expected_interval':
                       r'Expected: %(xlabel)s$\in '
                       r'[%(lower_interval).3f, %(upper_interval).3f]$'})
        ax = plot.draw('m', xlabel='m', draw_interval=True)
        texts = [t.get_text() for t in ax.texts]
        assert any(re.search(r'Expected: m\$\\in \[N\.A\., 2\.\d{3}\]\$', t)
                   for t in texts)
        # the untouched observed template keeps the default 2 decimals
        assert any(re.search(r'Observed: m\$\\in \[N\.A\., 2\.\d{2}\]\$', t)
                   for t in texts)

    def test_a_partial_config_override_keeps_the_rest(self):
        plot = UpperLimit2DPlot(
            make_crossing_limits(), analysis_label_options=None,
            config={'interval_options': {'loc': (0.5, 0.8)}})
        ax = plot.draw('m', xlabel='m', draw_interval=True)
        annotations = [t for t in ax.texts
                       if t.get_text().startswith('Expected')]
        # the overridden loc places the block; the untouched dy still
        # spaces the lines from it
        assert (0.5, 0.8) in [tuple(t.xy) for t in annotations]

    def test_a_partial_option_argument_keeps_the_rest(self):
        plot = UpperLimit2DPlot(make_crossing_limits(),
                                analysis_label_options=None)
        ax = plot.draw('m', xlabel='m')
        plot.draw_intervals(ax, plot.data, 'm', xlabel='m',
                            option={'loc': (0.5, 0.5)})
        annotations = [t for t in ax.texts if t.get_text().startswith('Expected')]
        assert (0.5, 0.5) in [tuple(t.xy) for t in annotations]

    def test_the_class_config_is_not_mutated(self):
        before = {key: dict(value) if isinstance(value, dict) else value
                  for key, value in UpperLimit2DPlot.CONFIG.items()}
        plot = UpperLimit2DPlot(
            make_crossing_limits(), analysis_label_options=None,
            config={'interval_options': {'dy': 0.08}})
        plot.draw('m', xlabel='m', draw_interval=True, draw_length=True)
        after = {key: dict(value) if isinstance(value, dict) else value
                 for key, value in UpperLimit2DPlot.CONFIG.items()}
        assert after == before


class TestDrawSingleDataSurface:
    """draw_single_data styles its artists through the styles surface and
    takes no per-dataset config."""

    def test_draw_single_data_takes_no_config(self, limits):
        plot = UpperLimit2DPlot(limits)
        ax = plot.draw('m')
        with pytest.raises(TypeError):
            plot.draw_single_data(ax, plot.data, config={'anything': 1})


class TestConstraintStacking:
    """A multi-dataset draw stacks every dataset's annotation lines in one
    block instead of overprinting, and a per-dataset text is an ordinary
    dataset-scoped label-map entry."""

    def test_interval_lines_stack_across_datasets(self):
        plot = UpperLimit2DPlot(
            {'a': make_crossing_limits(), 'b': make_crossing_limits()},
            analysis_label_options=None)
        ax = plot.draw('m', datasets=['a', 'b'], xlabel='m', draw_interval=True)
        annotations = [t for t in ax.texts
                       if t.get_text().startswith(('Expected', 'Observed'))]
        heights = [tuple(t.xy) for t in annotations]
        assert len(heights) == 4
        assert len(set(heights)) == 4

    def test_a_dataset_scoped_interval_label(self):
        plot = UpperLimit2DPlot(
            {'a': make_crossing_limits(), 'b': make_crossing_limits()},
            analysis_label_options=None,
            label_map={'b.expected_interval': r'B only: %(upper_interval).2f'})
        ax = plot.draw('m', datasets=['a', 'b'], xlabel='m', draw_interval=True,
                       draw_observed=False)
        texts = [t.get_text() for t in ax.texts]
        assert any(t.startswith('B only:') for t in texts)
        assert any(t.startswith('Expected:') for t in texts)
