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
    return pd.DataFrame({'-2': x - 2 + offset, '-1': x - 1 + offset,
                         '0': x + offset, '1': x + 1 + offset,
                         '2': x + 2 + offset, 'obs': x + 0.5 + offset},
                        index=x)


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
        plot.draw()
        assert band_by_label(plot, ONE_SIGMA).get_hatch() is None

    def test_band_key_styles_the_band(self, limits):
        # the un-scoped key reaches the band of a lone dataset
        plot = UpperLimit2DPlot(
            limits, styles={'1sigma.fill_between': {'hatch': 'oo'}})
        plot.draw()
        assert band_by_label(plot, ONE_SIGMA).get_hatch() == 'oo'
        assert band_by_label(plot, TWO_SIGMA).get_hatch() is None

    def test_base_entry_styles_every_band(self, limits):
        plot = UpperLimit2DPlot(limits, styles={'fill_between': {'hatch': 'xx'}})
        plot.draw()
        assert band_by_label(plot, ONE_SIGMA).get_hatch() == 'xx'
        assert band_by_label(plot, TWO_SIGMA).get_hatch() == 'xx'

    def test_color_map_sets_the_facecolor(self, limits):
        plot = UpperLimit2DPlot(limits, color_map={'2sigma': 'red'})
        plot.draw()
        facecolor = band_by_label(plot, TWO_SIGMA).get_facecolor()[0]
        assert tuple(facecolor[:3]) == (1.0, 0.0, 0.0)


class TestTwoDatasets:

    @pytest.fixture
    def plot(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_data(make_limits(offset=1.5), draw_errorband=True)
        return plot

    def test_the_datasets_hatch_differently(self, plot):
        plot.draw()
        hatches = [c.get_hatch() for c in plot.axes[0].collections]
        assert set(hatches) == {'///', '\\\\\\'}

    def test_dataset_scoped_key_styles_one_band(self, plot):
        plot.styles_map['secondary.1sigma'] = {'fill_between': {'hatch': 'oo'}}
        plot.draw()
        hatches = {c.get_hatch() for c in plot.axes[0].collections}
        assert 'oo' in hatches

    def test_band_key_reaches_both_datasets(self, limits):
        # a '<key>' entry written for a lone dataset keeps working once a
        # secondary is added: the cascade visits it under both scopes
        plot = UpperLimit2DPlot(
            limits, styles={'1sigma.fill_between': {'linewidth': 3}})
        plot.add_data(make_limits(offset=1.5), draw_errorband=True)
        plot.draw()
        widths = [c.get_linewidth()[0] for c in plot.axes[0].collections
                  if c.get_label() == ONE_SIGMA]
        assert widths == [3.0, 3.0]

    def test_scoped_color_overrides_the_standard_one(self, plot):
        plot.color_map['secondary.2sigma'] = 'purple'
        plot.draw()
        facecolors = [tuple(c.get_facecolor()[0][:3])
                      for c in plot.axes[0].collections
                      if c.get_label() == TWO_SIGMA]
        assert len(set(facecolors)) == 2

    def test_add_data_colors_land_on_the_secondary(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_data(make_limits(offset=1.5), colors={'2sigma': 'purple'},
                      draw_errorband=True)
        assert plot.color_map['secondary.2sigma'] == 'purple'

    def test_add_data_labels_land_on_the_secondary(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_data(make_limits(offset=1.5), labels={'1sigma': 'ALT 1s'},
                      draw_errorband=True)
        assert plot.label_map['secondary.1sigma'] == 'ALT 1s'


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
        'name', ['expected', 'observed', 'primary', 'secondary'])
    def test_a_name_spelling_the_vocabulary_is_rejected(self, plot, name):
        with pytest.raises(ValueError, match='is reserved'):
            plot.add_curve(self.X, self.X * 2, name=name)

    @pytest.mark.parametrize(
        'name', ['expected', 'observed', 'primary', 'secondary'])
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
        plot.draw()
        ys = self._band_y(plot)
        assert ys.min() == pytest.approx(self.X.min() - 1.0)
        assert ys.max() == pytest.approx(self.X.max() + 1.0)

    def test_add_curve_offset_band_sits_around_the_curve(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_curve(self.X, self.X, yerrlo=np.full(5, 0.25),
                       yerrhi=np.full(5, 0.5), offset_error=True,
                       fill_styles=self.FILL)
        plot.draw()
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
        plot.draw(draw_theory_curve=True)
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

    def test_a_dataset_scope_leads_only_a_two_part_key(self, plot):
        # why 'primary' and 'secondary' are reserved against the future rather
        # than against a defect: they lead a two-part scope, which an artist
        # name cannot spell, so neither resolves anything today
        assert plot.get_target_styles('plot', 'primary') == \
            plot.get_target_styles('plot', 'run2')


class TestDatasetCap:

    def test_a_second_add_data_raises(self, limits):
        plot = UpperLimit2DPlot(limits)
        plot.add_data(make_limits(offset=1.5))
        with pytest.raises(RuntimeError, match='at most two'):
            plot.add_data(make_limits(offset=3.0))

    def test_two_datasets_through_the_constructor_raise(self, limits):
        with pytest.raises(RuntimeError, match='at most two'):
            UpperLimit2DPlot(limits, additional_data=[
                {'data': make_limits(offset=1.5)},
                {'data': make_limits(offset=3.0)},
            ])

    def test_one_dataset_through_the_constructor_is_accepted(self, limits):
        plot = UpperLimit2DPlot(
            limits, additional_data=[{'data': make_limits(offset=1.5)}])
        assert len(plot.additional_data) == 1


class TestUnhatching:
    """Hatching is a styles default, not a draw argument: it is dropped by
    overriding the entries that set it."""

    NO_HATCH = {f'{domain}.{key}.fill_between': {'hatch': None}
                for domain in ('primary', 'secondary')
                for key in ('1sigma', '2sigma')}

    def test_overriding_the_scoped_entries_drops_the_hatch(self, limits):
        plot = UpperLimit2DPlot(limits, styles=self.NO_HATCH)
        plot.add_data(make_limits(offset=1.5), draw_errorband=True)
        plot.draw()
        assert all(c.get_hatch() is None for c in plot.axes[0].collections)

    def test_dropping_the_hatch_keeps_the_per_dataset_alpha(self, limits):
        plot = UpperLimit2DPlot(limits, styles=self.NO_HATCH)
        plot.add_data(make_limits(offset=1.5), draw_errorband=True)
        plot.draw()
        assert {c.get_alpha() for c in plot.axes[0].collections} == {0.9, 0.8}

    def test_the_base_entry_does_not_reach_a_scoped_hatch(self, limits):
        # the dataset-scoped default is more specific than the base entry, so
        # it stands: unhatching goes through the scoped entries
        plot = UpperLimit2DPlot(limits, styles={'fill_between': {'hatch': None}})
        plot.add_data(make_limits(offset=1.5), draw_errorband=True)
        plot.draw()
        assert {c.get_hatch() for c in plot.axes[0].collections} == {'///', '\\\\\\'}

    def test_draw_takes_no_hatch_argument(self, limits):
        plot = UpperLimit2DPlot(limits)
        with pytest.raises(TypeError, match='draw_hatch'):
            plot.draw(draw_hatch=False)


class TestNoMutation:

    def test_the_class_styles_survive_a_draw(self, limits):
        before = UpperLimit2DPlot.STYLES['fill_between'].copy()
        plot = UpperLimit2DPlot(limits)
        plot.add_data(make_limits(offset=1.5), draw_errorband=True)
        plot.draw()
        plot.draw()
        assert UpperLimit2DPlot.STYLES['fill_between'] == before

    def test_the_class_color_map_survives_a_draw(self, limits):
        before = dict(UpperLimit2DPlot.COLOR_MAP)
        plot = UpperLimit2DPlot(limits)
        plot.add_data(make_limits(offset=1.5), colors={'2sigma': 'purple'},
                      draw_errorband=True)
        plot.draw()
        assert dict(UpperLimit2DPlot.COLOR_MAP) == before


class TestStyleCollisions:

    @pytest.mark.parametrize('key', ['hatch', 'alpha', 'facecolor', 'label'])
    def test_a_derived_key_in_user_styles_does_not_collide(self, limits, key):
        value = {'hatch': 'oo', 'alpha': 0.4, 'facecolor': 'red',
                 'label': 'mine'}[key]
        plot = UpperLimit2DPlot(limits, styles={'fill_between': {key: value}})
        plot.add_data(make_limits(offset=1.5), draw_errorband=True)
        plot.draw()

    def test_a_user_annotate_xycoords_does_not_collide_and_wins(self, limits):
        plot = UpperLimit2DPlot(limits,
                                styles={'annotate': {'xycoords': 'data'}})
        ax = plot.draw(xlabel='x', draw_interval=True)
        annotations = [t for t in ax.texts if isinstance(t, Annotation)]
        assert annotations
        assert all(a.xycoords == 'data' for a in annotations)

    def test_the_constraint_defaults_to_axes_fraction(self, limits):
        plot = UpperLimit2DPlot(limits)
        ax = plot.draw(xlabel='x', draw_interval=True)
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
        default_ax = UpperLimit2DPlot(limits).draw(
            draw_errorband=True, draw_observed=True, draw_expected=True)
        default_ys = self._line_ys(default_ax)
        renamed_ax = UpperLimit2DPlot(
            limits.rename(columns=self.RENAMES), column_map=self.COLUMN_MAP).draw(
            draw_errorband=True, draw_observed=True, draw_expected=True)
        assert self._line_ys(renamed_ax) == default_ys

    def test_a_partial_override_keeps_the_rest(self):
        frame = make_limits().rename(columns={'obs': 'data'})
        plot = UpperLimit2DPlot(frame, column_map={'observed': 'data'})
        assert plot.column_map['observed'] == 'data'
        assert plot.column_map['expected'] == '0'          # default kept
        plot.draw(draw_observed=True, draw_expected=True, draw_errorband=True)

    def test_the_band_reads_the_mapped_columns(self, limits):
        """A renamed 1sigma band spans the mapped lower/upper columns."""
        renamed = UpperLimit2DPlot(limits.rename(columns=self.RENAMES),
                                   column_map=self.COLUMN_MAP)
        renamed.draw(draw_errorband=True)
        band_ys = band_by_label(renamed, ONE_SIGMA).get_paths()[0].vertices[:, 1]
        assert np.isclose(band_ys.min(), limits['-1'].min())
        assert np.isclose(band_ys.max(), limits['1'].max())

    def test_the_shared_declaration_is_not_mutated(self, limits):
        before = dict(DEFAULT_LIMIT_COLUMN_MAP)
        plot = UpperLimit2DPlot(limits.rename(columns=self.RENAMES),
                                column_map=self.COLUMN_MAP)
        plot.draw(draw_errorband=True, draw_observed=True, draw_expected=True)
        plot.column_map['expected'] = 'mutated'     # an instance edit stays local
        assert dict(DEFAULT_LIMIT_COLUMN_MAP) == before


class TestIntervalAnnotation:
    """The allowed-interval annotation survives a limit curve crossing the
    theory line exactly at a sampled point of the interpolation grid."""

    @staticmethod
    def _draw(offset):
        x = np.linspace(0.5, 5, 9)
        frame = pd.DataFrame(
            {'-2': x - 0.2 + offset, '-1': x - 0.1 + offset, '0': x + offset,
             '1': x + 0.1 + offset, '2': x + 0.2 + offset,
             'obs': x + 0.037 + offset},
            index=x)
        plot = UpperLimit2DPlot(frame, analysis_label_options=None)
        return plot.draw(draw_interval=True)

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
        plot.draw()
        assert band_by_label(plot, ONE_SIGMA).get_hatch() == 'oo'
def make_crossing_limits():
    """Limit curves crossing the mu=1 theory line between grid samples."""
    x = np.linspace(0.5, 5, 10)
    return pd.DataFrame({'0': 2.03 / x, '-1': 1.6 / x, '1': 2.4 / x,
                         '-2': 1.2 / x, '2': 2.8 / x, 'obs': 2.13 / x},
                        index=x)


class TestConstraintOptions:
    """The constraint annotation options merge over the class defaults, so a
    partial override keeps the remaining options."""

    def test_the_default_annotation_is_unchanged(self):
        plot = UpperLimit2DPlot(make_crossing_limits(),
                                analysis_label_options=None)
        ax = plot.draw(xlabel='m', draw_interval=True)
        texts = [t.get_text() for t in ax.texts]
        assert 'Expected: m$\\in [N.A., 2.04]$' in texts
        assert 'Observed: m$\\in [N.A., 2.15]$' in texts

    def test_the_decimal_precision_lives_in_the_template(self):
        # the bounds are raw floats: a label-map template sets the precision
        assert 'decimal_place' not in \
            UpperLimit2DPlot.CONFIG['constraint_options']
        plot = UpperLimit2DPlot(
            make_crossing_limits(), analysis_label_options=None,
            label_map={'expected_interval':
                       r'Expected: %(xlabel)s$\in '
                       r'[%(lower_interval).3f, %(upper_interval).3f]$'})
        ax = plot.draw(xlabel='m', draw_interval=True)
        texts = [t.get_text() for t in ax.texts]
        assert any(re.search(r'Expected: m\$\\in \[N\.A\., 2\.\d{3}\]\$', t)
                   for t in texts)
        # the untouched observed template keeps the default 2 decimals
        assert any(re.search(r'Observed: m\$\\in \[N\.A\., 2\.\d{2}\]\$', t)
                   for t in texts)

    def test_a_partial_config_override_keeps_the_rest(self):
        plot = UpperLimit2DPlot(
            make_crossing_limits(), analysis_label_options=None,
            config={'constraint_options': {'loc': (0.5, 0.8)}})
        ax = plot.draw(xlabel='m', draw_interval=True)
        annotations = [t for t in ax.texts
                       if t.get_text().startswith('Expected')]
        # the overridden loc places the block; the untouched dy still
        # spaces the lines from it
        assert (0.5, 0.8) in [tuple(t.xy) for t in annotations]

    def test_a_partial_option_argument_keeps_the_rest(self):
        plot = UpperLimit2DPlot(make_crossing_limits(),
                                analysis_label_options=None)
        ax = plot.draw(xlabel='m')
        plot.draw_constraint(ax, plot.data, xlabel='m',
                             option={'loc': (0.5, 0.5)})
        annotations = [t for t in ax.texts if t.get_text().startswith('Expected')]
        assert (0.5, 0.5) in [tuple(t.xy) for t in annotations]

    def test_the_class_config_is_not_mutated(self):
        before = {key: dict(value) if isinstance(value, dict) else value
                  for key, value in UpperLimit2DPlot.CONFIG.items()}
        plot = UpperLimit2DPlot(
            make_crossing_limits(), analysis_label_options=None,
            config={'constraint_options': {'dy': 0.08}})
        plot.draw(xlabel='m', draw_interval=True, draw_length=True)
        after = {key: dict(value) if isinstance(value, dict) else value
                 for key, value in UpperLimit2DPlot.CONFIG.items()}
        assert after == before


class TestPerDatasetConfigRemoved:
    """The per-dataset config option was accepted and silently ignored; it is
    rejected outright now."""

    def test_add_data_takes_no_config(self, limits):
        plot = UpperLimit2DPlot(limits)
        with pytest.raises(TypeError):
            plot.add_data(make_limits(offset=0.5), config={'anything': 1})

    def test_draw_single_data_takes_no_config(self, limits):
        plot = UpperLimit2DPlot(limits)
        ax = plot.draw()
        with pytest.raises(TypeError):
            plot.draw_single_data(ax, plot.data, config={'anything': 1})
