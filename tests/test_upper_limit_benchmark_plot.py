import copy

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from quickstats.plots import UpperLimitBenchmarkPlot


def _data(scale=1.0):
    """Limit data: expected in '0', bands in '-2'/'-1'/'1'/'2', observed in 'obs'."""
    exp = np.array([10.0, 20.0, 15.0]) * scale
    return pd.DataFrame(
        {
            '0': exp,
            '-2': exp * 0.5,
            '-1': exp * 0.75,
            '1': exp * 1.25,
            '2': exp * 1.5,
            'obs': exp * 1.1,
        },
        index=['BM1', 'BM2', 'BM3'],
    )


class TestUpperLimitBenchmarkPlot:
    """Basic tests for UpperLimitBenchmarkPlot's styling interface."""

    @pytest.fixture
    def plot(self):
        return UpperLimitBenchmarkPlot(_data())

    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close('all')

    def test_draw_default(self, plot):
        """A primary + default alternative dataset draws without overrides."""
        plot.add_alternative_data(_data(1.3))
        ax = plot.draw()
        assert len(ax.containers) > 0
        assert ax.get_legend() is not None

    def test_default_alt_styling(self, plot):
        """The default 'alt' domain ships its own marker/color/label defaults."""
        plot.add_alternative_data(_data(1.3))
        assert plot._get_element_styles('errorbar', 'expected', None)['marker'] == 'o'
        assert plot._get_element_styles('errorbar', 'expected', 'alt')['marker'] == '^'
        assert plot._get_element_styles('errorbar', 'observed', 'alt')['marker'] == '^'
        assert plot.get_target_color('expected', 'alt') == 'r'
        assert plot.get_target_label('expected', 'alt').startswith('Alt.')

    def test_add_alternative_data_maps(self, plot):
        """color_map/label_map/styles_map key by element; the domain is prepended."""
        plot.add_alternative_data(
            _data(1.5),
            name='run2',
            color_map={'expected': 'purple'},
            label_map={'expected': 'Run 2 expected'},
            styles_map={'expected': {'errorbar': {'marker': 's'}}},
        )
        assert plot.get_target_color('expected', 'run2') == 'purple'
        assert plot.get_target_label('expected', 'run2') == 'Run 2 expected'
        styles = plot._get_element_styles('errorbar', 'expected', 'run2')
        assert styles['marker'] == 's'
        # the override replaces only the domain diff: base errorbar options survive
        assert styles['elinewidth'] == 1
        # an element without a run2 style override falls back to the base marker
        assert plot._get_element_styles('errorbar', 'observed', 'run2')['marker'] == 'o'
        plot.draw()

    def test_ctor_domain_qualified_maps(self):
        """Domain-qualified keys can be supplied to the constructor directly."""
        plot = UpperLimitBenchmarkPlot(
            _data(),
            color_map={'alt.expected': 'green'},
            label_map={'alt.expected': 'Ctor alt'},
            styles_map={'alt.expected': {'errorbar': {'marker': 'D'}}},
        )
        plot.add_alternative_data(_data(1.2))
        assert plot._get_element_styles('errorbar', 'expected', 'alt')['marker'] == 'D'
        assert plot.get_target_color('expected', 'alt') == 'green'
        assert plot.get_target_label('expected', 'alt') == 'Ctor alt'

    def test_alt_name_none_raises(self, plot):
        """A dataset must register under a domain name."""
        with pytest.raises(RuntimeError):
            plot.add_alternative_data(_data(), name=None)

    def test_user_style_collision(self):
        """User styles carrying artist kwargs must not raise a duplicate-kwarg TypeError."""
        plot = UpperLimitBenchmarkPlot(
            _data(),
            styles={
                'errorbar': {'marker': 'v', 'color': 'orange'},
                'fill_between': {'facecolor': 'pink', 'label': 'x', 'alpha': 0.3},
            },
        )
        plot.add_alternative_data(_data(1.4))
        plot.draw()  # must not raise

    def test_no_class_state_mutation(self):
        """Drawing never mutates the shared class-level maps."""
        before_styles = copy.deepcopy(UpperLimitBenchmarkPlot.STYLES_MAP)
        before_colors = copy.deepcopy(UpperLimitBenchmarkPlot.COLOR_MAP)
        plot = UpperLimitBenchmarkPlot(_data())
        plot.add_alternative_data(
            _data(1.1),
            name='run2',
            color_map={'expected': 'cyan'},
            styles_map={'expected': {'errorbar': {'marker': 'X'}}},
        )
        plot.draw()
        assert UpperLimitBenchmarkPlot.STYLES_MAP == before_styles
        assert UpperLimitBenchmarkPlot.COLOR_MAP == before_colors

    def test_alt_legend_keys_domain_qualified(self, plot):
        """Alt-dataset legend handles register under '<target>.<element>' — the same
        key convention as color_map / styles_map, not an ad-hoc 'element_target'."""
        plot.add_alternative_data(_data(1.3), name='alt')
        plot.draw(alt_draw_options={'alt': {}})
        keys = list(plot.legend_data.domains)
        assert 'alt.expected' in keys
        assert 'alt.2sigma' in keys
        assert 'expected_alt' not in keys
        # addressable with the same key a user would put in color_map / styles_map
        handles, labels = plot.get_legend_handles_labels(targets=['expected', 'alt.expected'])
        assert labels == ['Expected limit (95% CL)', 'Alt. Expected limit (95% CL)']
