"""Tests for UpperLimit2DPlot's dataset-scoped band styling."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import UpperLimit2DPlot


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
        plot.styles['secondary.1sigma.fill_between'] = {'hatch': 'oo'}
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
