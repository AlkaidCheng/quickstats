"""Tests for MultiDataPlot's target-name registration."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import General1DPlot, Likelihood1DPlot
from quickstats.plots.multi_data_plot import MultiDataPlot


@pytest.fixture
def scan():
    x = np.linspace(-2, 2, 21)
    return pd.DataFrame({'mu': x, 'qmu': x ** 2})


class TestTargetRegistration:
    """A data key names a target, which becomes a domain component, so it
    is registered as a naming atom."""

    def test_a_target_name_is_registered(self, scan):
        plot = Likelihood1DPlot({'a': scan, 'b': scan})
        assert {a: e.role for a, e in plot._name_roles.items()} == \
            {'a': 'dataset', 'b': 'dataset'}

    def test_a_target_atom_is_persistent(self, scan):
        # a target is declared once, not bound by a draw
        plot = Likelihood1DPlot({'a': scan})
        plot.reset_metadata()
        assert plot._name_roles['a'] == ('dataset', False)

    def test_a_dotted_target_name_is_rejected(self, scan):
        # the separator would make the name a two-component domain, silently
        # inheriting anything scoped to its tail
        with pytest.raises(ValueError, match=r"contains '\.'"):
            Likelihood1DPlot({'a': scan, 'x.a': scan})

    def test_a_wildcard_target_name_is_rejected(self, scan):
        with pytest.raises(ValueError, match=r"contains '\*'"):
            Likelihood1DPlot({'run*': scan})

    def test_the_single_data_form_registers_nothing(self, scan):
        # a lone dataset is un-scoped: its key is None and names nothing
        plot = Likelihood1DPlot(scan)
        assert list(plot.data) == [None]
        assert plot._name_roles == {}

    def test_a_target_name_cannot_take_a_second_role(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        with pytest.raises(ValueError, match='both as a dataset'):
            plot._register_name('a', 'series')

    def test_reloading_data_registers_the_new_targets(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        plot.load_data({'a': scan, 'c': scan})
        assert plot._name_roles['c'].role == 'dataset'

    def test_reloading_data_drops_the_replaced_targets(self, scan):
        # an atom outliving its dataset refused that name for the plot's life
        plot = Likelihood1DPlot({'a': scan})
        plot.load_data({'b': scan})
        assert list(plot._name_roles) == ['b']

    def test_a_replaced_target_name_is_free_for_another_role(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        plot.load_data({'b': scan})
        plot._register_name('a', 'series')
        assert plot._name_roles['a'].role == 'series'

    def test_the_single_data_form_drops_the_replaced_targets(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        plot.load_data(scan)
        assert plot._name_roles == {}

    def test_reloading_rejects_a_dotted_target(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        with pytest.raises(ValueError, match=r"contains '\.'"):
            plot.load_data({'y.a': scan})


class TestRegistrationCoversTheFamily:
    """One registration in AbstractPlot.load_data (via register_data_names)
    reaches every plot class; General1DPlot witnesses the family."""

    def test_general_1d_rejects_a_dotted_target(self):
        with pytest.raises(ValueError, match=r"contains '\.'"):
            General1DPlot({'s.1': pd.DataFrame({'x': [1, 2], 'y': [1, 2]})})

    def test_every_data_class_derives_from_multi_data_plot(self):
        # the family still shares the MultiDataPlot draw surface (targets=)
        assert issubclass(Likelihood1DPlot, MultiDataPlot)
        assert issubclass(General1DPlot, MultiDataPlot)


class TestDrawingStillWorks:
    """load_data moved after super().__init__, which is where the ledger it
    registers into is created."""

    def test_a_plot_still_draws(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        plot.draw(xattrib='mu', yattrib='qmu')
        assert len(plot.axes[0].lines) > 0

    def test_the_data_survives_the_reorder(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        assert list(plot.data) == ['a']
        assert plot.data['a'].equals(scan)


class TestResolveTargetsDiagnostics:
    """The invalid-target error must name the offenders, which may mix None
    with strings."""

    def test_mixed_invalid_targets_raise_the_diagnostic(self, scan):
        plot = General1DPlot({'a': scan, 'b': scan})
        with pytest.raises(ValueError, match='Invalid targets'):
            plot.resolve_targets(['bad', None])

    def test_string_invalid_targets_are_named(self, scan):
        plot = General1DPlot({'a': scan, 'b': scan})
        with pytest.raises(ValueError, match="'bad'"):
            plot.resolve_targets(['bad'])


class TestConstructorSurface:
    """The standard template option is accepted and merged beneath the
    explicit options, for the whole MultiDataPlot family."""

    def test_template_option_is_accepted_and_merged(self, scan):
        plot = MultiDataPlot(scan,
                             template={'label_map': {'mu': 'Templated'}})
        assert plot.label_map['mu'] == 'Templated'

    def test_explicit_options_beat_the_template(self, scan):
        plot = MultiDataPlot(scan, label_map={'mu': 'Explicit'},
                             template={'label_map': {'mu': 'Templated'}})
        assert plot.label_map['mu'] == 'Explicit'
