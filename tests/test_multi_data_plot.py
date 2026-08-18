"""Tests for MultiDataPlot's dataset surface: name registration, selection
diagnostics and the constructor."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from quickstats.plots import (
    General1DPlot,
    General2DPlot,
    HistogramPlot,
    Likelihood1DPlot,
)
from quickstats.plots.multi_data_plot import MultiDataPlot


@pytest.fixture
def scan():
    x = np.linspace(-2, 2, 21)
    return pd.DataFrame({'mu': x, 'qmu': x ** 2})


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


class TestDatasetRegistration:
    """A dict key names a dataset, which becomes a domain component, so it
    is registered as a 'dataset' naming atom."""

    def test_a_dataset_name_is_registered(self, scan):
        plot = Likelihood1DPlot({'a': scan, 'b': scan})
        assert {a: e.role for a, e in plot._name_roles.items()} == \
            {'a': 'dataset', 'b': 'dataset'}

    def test_a_dataset_atom_is_persistent(self, scan):
        # a dataset name is declared once, not bound by a draw
        plot = Likelihood1DPlot({'a': scan})
        plot.reset_metadata()
        assert plot._name_roles['a'] == ('dataset', False)

    def test_a_dotted_dataset_name_is_rejected(self, scan):
        # the separator would make the name a two-component domain, silently
        # inheriting anything scoped to its tail
        with pytest.raises(ValueError, match=r"contains '\.'"):
            Likelihood1DPlot({'a': scan, 'x.a': scan})

    def test_a_wildcard_dataset_name_is_rejected(self, scan):
        with pytest.raises(ValueError, match=r"contains '\*'"):
            Likelihood1DPlot({'run*': scan})

    def test_a_none_key_is_rejected_with_guidance(self, scan):
        # one unnamed dataset is passed directly, not as a mapping
        with pytest.raises(ValueError, match='not under a None key'):
            Likelihood1DPlot({None: scan})

    def test_a_non_string_key_is_rejected(self, scan):
        with pytest.raises(ValueError, match='not a non-empty string'):
            Likelihood1DPlot({1: scan})

    def test_a_dataset_name_cannot_take_a_second_role(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        with pytest.raises(ValueError, match='both as a dataset'):
            plot._register_name('a', 'series')

    def test_reloading_data_registers_the_new_datasets(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        plot.load_data({'a': scan, 'c': scan})
        assert plot._name_roles['c'].role == 'dataset'

    def test_reloading_data_drops_the_replaced_datasets(self, scan):
        # an atom outliving its dataset refused that name for the plot's life
        plot = Likelihood1DPlot({'a': scan})
        plot.load_data({'b': scan})
        assert list(plot._name_roles) == ['b']

    def test_a_replaced_dataset_name_is_free_for_another_role(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        plot.load_data({'b': scan})
        plot._register_name('a', 'series')
        assert plot._name_roles['a'].role == 'series'

    def test_reloading_rejects_a_dotted_name(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        with pytest.raises(ValueError, match=r"contains '\.'"):
            plot.load_data({'y.a': scan})


class TestSingleFrameData:
    """A lone DataFrame is stored bare: it is one unnamed dataset, so it
    registers no naming atom."""

    def test_the_frame_is_stored_bare(self, scan):
        plot = Likelihood1DPlot(scan)
        assert isinstance(plot.data, pd.DataFrame)
        assert plot.data.equals(scan)

    def test_it_registers_nothing(self, scan):
        assert Likelihood1DPlot(scan)._name_roles == {}

    def test_it_is_single_data_and_names_nothing(self, scan):
        plot = Likelihood1DPlot(scan)
        assert plot.is_single_data()
        assert plot.dataset_names == []

    def test_reloading_it_drops_the_previous_atoms(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        plot.load_data(scan)
        assert plot._name_roles == {}

    def test_get_dataset_reads_it(self, scan):
        assert Likelihood1DPlot(scan).get_dataset().equals(scan)


class TestNamedData:
    """Dict-form data stores each dataset under its name."""

    def test_the_datasets_are_stored_by_name(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        assert not plot.is_single_data()
        assert plot.dataset_names == ['a']
        assert plot.get_dataset('a').equals(scan)

    def test_a_named_plot_draws(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        plot.draw(xattrib='mu', yattrib='qmu')
        assert len(plot.axes[0].lines) > 0

    def test_a_dataset_reader_error_names_the_dataset(self, scan):
        # the family reads each dataset as a DataFrame; a failure names the
        # key it belongs to
        with pytest.raises(TypeError, match=r"data\['b'\]"):
            MultiDataPlot({'a': scan, 'b': 3.14})


class TestRegistrationCoversTheFamily:
    """One registration in AbstractPlot.load_data (via register_data_names)
    reaches every plot class; General1DPlot witnesses the family."""

    def test_general_1d_rejects_a_dotted_name(self):
        with pytest.raises(ValueError, match=r"contains '\.'"):
            General1DPlot({'s.1': pd.DataFrame({'x': [1, 2], 'y': [1, 2]})})

    def test_every_data_class_derives_from_multi_data_plot(self):
        # the family shares the MultiDataPlot dataset surface (datasets=)
        assert issubclass(Likelihood1DPlot, MultiDataPlot)
        assert issubclass(General1DPlot, MultiDataPlot)
        assert issubclass(General2DPlot, MultiDataPlot)
        assert issubclass(HistogramPlot, MultiDataPlot)


class TestSelectionDiagnostics:
    """A datasets= selection resolves through resolve_datasets, which
    validates it against the loaded data and names the offenders."""

    def test_no_selection_resolves_to_every_dataset_in_order(self, scan):
        plot = General1DPlot({'a': scan, 'b': scan})
        assert plot.resolve_datasets() == ['a', 'b']

    def test_a_selection_orders_the_resolution(self, scan):
        plot = General1DPlot({'a': scan, 'b': scan})
        assert plot.resolve_datasets(['b', 'a']) == ['b', 'a']

    def test_no_selection_on_single_frame_data_is_the_unnamed_dataset(self, scan):
        assert General1DPlot(scan).resolve_datasets() == [None]

    def test_a_selection_over_single_frame_data_raises(self, scan):
        with pytest.raises(ValueError, match='single-frame'):
            General1DPlot(scan).resolve_datasets(['a'])

    def test_unknown_names_raise_the_diagnostic(self, scan):
        plot = General1DPlot({'a': scan, 'b': scan})
        with pytest.raises(ValueError, match='unknown dataset name'):
            plot.resolve_datasets(['bad', 'worse'])

    def test_the_diagnostic_names_the_offenders(self, scan):
        plot = General1DPlot({'a': scan, 'b': scan})
        with pytest.raises(ValueError, match="'bad'"):
            plot.resolve_datasets(['bad'])

    def test_a_bare_string_selection_is_rejected(self, scan):
        # a string iterates as characters, so it is refused with the fix
        plot = General1DPlot({'a': scan, 'b': scan})
        with pytest.raises(TypeError, match='not a string'):
            plot.resolve_datasets('a')

    def test_an_empty_selection_is_rejected(self, scan):
        plot = General1DPlot({'a': scan, 'b': scan})
        with pytest.raises(ValueError, match='at least one dataset'):
            plot.resolve_datasets([])

    def test_resolving_without_data_is_refused(self):
        with pytest.raises(RuntimeError, match='no data loaded'):
            General1DPlot(None).resolve_datasets()

    def test_a_duplicated_selection_is_rejected(self, scan):
        plot = General1DPlot({'a': scan, 'b': scan})
        with pytest.raises(ValueError, match='duplicates'):
            plot.resolve_datasets(['a', 'a'])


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
