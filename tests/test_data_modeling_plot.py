"""Tests for DataModelingPlot's reserved role names."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from quickstats.concepts import Histogram1D
from quickstats.plots import DataModelingPlot


@pytest.fixture
def hist():
    return Histogram1D(bin_content=np.array([1., 2., 3.]),
                       bin_edges=np.array([0., 1., 2., 3.]))


@pytest.fixture
def plot(hist):
    return DataModelingPlot({'obs': hist})


def role_styles(plot, domain, target):
    """What the draw loop resolves: the domain's styles, then the target's."""
    styles = dict(plot.get_target_styles('errorbar', domain, merge=False))
    styles.update(plot.get_target_styles('errorbar', target, merge=False))
    return styles


class TestReservedRoleNames:
    """The class scopes its entries by the role a target plays and by the
    model it is drawn against, so each of those words is a domain component
    and a target may not take one."""

    @pytest.mark.parametrize(
        'name', ['DATA', 'MODEL', 'COMPARISON', 'BINNED', 'ANALYTIC'])
    def test_a_target_named_after_a_role_is_rejected(self, hist, name):
        with pytest.raises(ValueError, match='is reserved'):
            DataModelingPlot({name: hist})

    @pytest.mark.parametrize('name', ['obs', 'pdf', 'data', 'model'])
    def test_an_ordinary_target_is_accepted(self, hist, name):
        # the class's own vocabulary is refused, not its spelling
        plot = DataModelingPlot({name: hist})
        assert list(plot.data_map) == [name]

    def test_the_whole_vocabulary_is_reserved(self):
        # the scope words are reserved too, though no target can reach them
        # today: that is a property of the cascade rather than of the name
        assert DataModelingPlot.RESERVED_NAMES == frozenset(
            {'DATA', 'MODEL', 'COMPARISON', 'BINNED', 'ANALYTIC'})


class TestTheDefectsTheRejectionCloses:
    """Each reserved name is reserved because the class's own lookups reach it."""

    def test_a_model_target_named_data_takes_the_data_markers(self, plot):
        clean = role_styles(plot, 'MODEL', 'signal')
        spelt = role_styles(plot, 'MODEL', 'DATA')
        assert clean['marker'] == 'none' and clean['linestyle'] == '-'
        # the model curve would render as a scatter of the data's markers
        assert spelt['marker'] == 'o' and spelt['linestyle'] == 'none'

    def test_a_data_target_named_model_takes_the_model_line(self, plot):
        clean = role_styles(plot, 'DATA', 'obs')
        spelt = role_styles(plot, 'DATA', 'MODEL')
        assert clean['marker'] == 'o' and clean['linestyle'] == 'none'
        assert spelt['marker'] == 'none' and spelt['linestyle'] == '-'

    def test_a_comparison_config_entry_reaches_the_comparison_panel(self, hist):
        # the panel resolves get_target_config(option, f'{scope}.COMPARISON'),
        # whose cascade visits the bare 'COMPARISON'
        plot = DataModelingPlot({'obs': hist})
        plot.config_map['COMPARISON'] = {'comparison_mode': 'HIJACKED'}
        assert plot.get_target_config(
            'comparison_mode', 'BINNED.COMPARISON') == 'HIJACKED'

    def test_a_scope_word_is_unreachable_from_the_key_it_leads(self, hist):
        # why the scope words are reserved against the future rather than
        # against a defect: the cascade is right-anchored, so a leading word
        # is a left prefix and is never visited. This pins the property the
        # reservation deliberately does not rely on.
        plot = DataModelingPlot({'obs': hist})
        plot.config_map['BINNED'] = {'comparison_mode': 'HIJACKED'}
        assert plot.get_target_config(
            'comparison_mode', 'BINNED.COMPARISON') == 'ratio'


class TestBinnedComparison:
    """The binned comparison panel draws with the class's declared histogram
    format instead of being rejected by the comparison validator."""

    def test_default_binned_comparison_draws(self, hist):
        plot = DataModelingPlot({'obs': hist, 'fit': hist})
        result = plot.draw(
            'obs', 'fit',
            comparison_options={'components': [{'reference': 'fit', 'target': 'obs'}]})
        assert isinstance(result, tuple) and len(result) == 2
        assert len(result[1].patches) > 0
