"""Tests for MultiDataPlot's dataset surface: the names a dataset may take,
how long their registration lasts, and the refusals a datasets= selection
raises."""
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


class TestDatasetNameRefusals:
    """A dataset name is a naming atom: a non-empty string free of the scope
    separator and the wildcard, whether it arrives at construction, at a
    reload, or through another class of the family."""

    @pytest.mark.parametrize('build, match', [
        pytest.param(lambda scan: Likelihood1DPlot({'a': scan, 'x.a': scan}),
                     r"contains '\.'", id='dotted'),
        pytest.param(lambda scan: Likelihood1DPlot({'run*': scan}),
                     r"contains '\*'", id='wildcard'),
        pytest.param(lambda scan: Likelihood1DPlot({1: scan}),
                     'not a non-empty string', id='non-string'),
        pytest.param(lambda scan: Likelihood1DPlot({'a': scan}).load_data(
            {'y.a': scan}), r"contains '\.'", id='dotted-on-reload'),
        pytest.param(lambda scan: General1DPlot({'s.1': scan}),
                     r"contains '\.'", id='another-class-of-the-family'),
    ])
    def test_a_bad_dataset_name_is_refused(self, scan, build, match):
        """A name breaking the atom grammar is refused where it enters."""
        with pytest.raises(ValueError, match=match):
            build(scan)


class TestDatasetRegistration:
    """A dict key names a dataset, which becomes a domain component, so it
    is registered as a 'dataset' naming atom for as long as that dataset is
    loaded."""

    def test_a_dataset_atom_is_persistent(self, scan):
        # a dataset name is declared once, not bound by a draw
        plot = Likelihood1DPlot({'a': scan})
        plot.reset_metadata()
        assert plot._name_roles['a'] == ('dataset', False)

    def test_reloading_a_single_frame_drops_the_previous_atoms(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        plot.load_data(scan)
        assert plot._name_roles == {}

    def test_a_dataset_reader_error_names_the_dataset(self, scan):
        # the family reads each dataset as a DataFrame; a failure names the
        # key it belongs to
        with pytest.raises(TypeError, match=r"data\['b'\]"):
            MultiDataPlot({'a': scan, 'b': 3.14})

    def test_a_none_key_is_rejected_with_guidance(self, scan):
        # one unnamed dataset is passed directly, not as a mapping
        with pytest.raises(ValueError, match='not under a None key'):
            Likelihood1DPlot({None: scan})

    def test_a_replaced_dataset_name_is_free_for_another_role(self, scan):
        plot = Likelihood1DPlot({'a': scan})
        plot.load_data({'b': scan})
        plot._register_name('a', 'series')
        assert plot._name_roles['a'].role == 'series'


class TestSelectionDiagnostics:
    """A datasets= selection resolves through resolve_datasets, which
    validates its shape against the loaded data."""

    def test_a_bare_string_selection_is_rejected(self, scan):
        # a string iterates as characters, so it is refused with the fix
        plot = General1DPlot({'a': scan, 'b': scan})
        with pytest.raises(TypeError, match='not a string'):
            plot.resolve_datasets('a')

    def test_a_duplicated_selection_is_rejected(self, scan):
        plot = General1DPlot({'a': scan, 'b': scan})
        with pytest.raises(ValueError, match='duplicates'):
            plot.resolve_datasets(['a', 'a'])
