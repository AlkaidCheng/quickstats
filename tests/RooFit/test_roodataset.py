"""
Tests for quickstats/interface/root/RooDataSet.py
"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pytest

from quickstats.concepts import Binning
from quickstats.interface.root import RooDataSet, RooRealVar

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_N_EVENTS       = 1000
_SEED           = 42
_UNIFORM_NBINS  = 10
_UNIFORM_LO     = 0.0
_UNIFORM_HI     = 1.0
_NONUNIFORM_EDGES = np.array([0.0, 0.1, 0.3, 0.6, 1.0])
_WEIGHT         = 2.0
_NAMED_BINNING  = "test_named_binning"
_OBS_LO, _OBS_HI = 105., 160.
_OBS_NBINS      = 55
_BLIND_ABOVE    = 120.


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    return np.random.default_rng(_SEED)


@pytest.fixture
def x_obs() -> "ROOT.RooRealVar":
    x = ROOT.RooRealVar("x_ds", "x", 0.5, _UNIFORM_LO, _UNIFORM_HI)
    ROOT.SetOwnership(x, False)
    return x


@pytest.fixture
def x_obs_2d() -> tuple["ROOT.RooRealVar", "ROOT.RooRealVar"]:
    x = ROOT.RooRealVar("x_2d_ds", "x", 0.5, _UNIFORM_LO, _UNIFORM_HI)
    y = ROOT.RooRealVar("y_2d_ds", "y", 0.5, _UNIFORM_LO, _UNIFORM_HI)
    ROOT.SetOwnership(x, False)
    ROOT.SetOwnership(y, False)
    return x, y


@pytest.fixture
def dataset_1d(x_obs, rng) -> "ROOT.RooDataSet":
    data_points = rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS)
    ds = ROOT.RooDataSet.from_numpy(
        {"x_ds": data_points}, ROOT.RooArgSet(x_obs)
    )
    return ds


@pytest.fixture
def dataset_2d(x_obs_2d, rng) -> "ROOT.RooDataSet":
    x, y = x_obs_2d
    data = {
        "x_2d_ds": rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS),
        "y_2d_ds": rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS),
    }
    ds = ROOT.RooDataSet.from_numpy(data, ROOT.RooArgSet(x, y))
    return ds


@pytest.fixture
def weighted_dataset_1d(x_obs, rng) -> "ROOT.RooDataSet":
    """A dataset whose every entry carries a weight of two."""
    weight = ROOT.RooRealVar("w_ds", "w", 1.0, 0.0, 10.0)
    ROOT.SetOwnership(weight, False)
    variables = ROOT.RooArgSet(x_obs, weight)
    ds = ROOT.RooDataSet("wds", "wds", variables, ROOT.RooFit.WeightVar(weight))
    for value in rng.uniform(_UNIFORM_LO, _UNIFORM_HI, _N_EVENTS):
        x_obs.setVal(float(value))
        ds.add(ROOT.RooArgSet(x_obs), _WEIGHT)
    return ds


@pytest.fixture(scope="module")
def uniform_binning() -> Binning:
    return Binning(_UNIFORM_NBINS, (_UNIFORM_LO, _UNIFORM_HI))


@pytest.fixture(scope="module")
def nonuniform_binning() -> Binning:
    return Binning(_NONUNIFORM_EDGES)


@pytest.fixture
def named_binning(x_obs, nonuniform_binning) -> str:
    """Register a named binning on x_obs and return its name."""
    from quickstats.interface.root.RooAbsBinning import RooAbsBinning
    rbinning = RooAbsBinning.create(nonuniform_binning)
    x_obs.setBinning(rbinning, _NAMED_BINNING)
    return _NAMED_BINNING


@pytest.fixture
def samples():
    """Uniform observable values covering the full observable range."""
    return np.random.default_rng(1234).uniform(_OBS_LO, _OBS_HI, _N_EVENTS)


@pytest.fixture
def observable():
    obs = ROOT.RooRealVar('myy', 'myy', 125)
    obs.setRange(_OBS_LO, _OBS_HI)
    obs.setBins(_OBS_NBINS)
    return obs


@pytest.fixture
def txt_file(tmp_path, samples):
    """A single-column text file holding the observable values."""
    path = tmp_path / 'dataset.txt'
    np.savetxt(path, samples)
    return str(path)


@pytest.fixture
def ntuple_file(tmp_path, samples):
    """A ROOT file holding a tree with an observable and a unit weight branch."""
    path = str(tmp_path / 'dataset.root')
    file = ROOT.TFile(path, 'RECREATE')
    tree = ROOT.TTree('tree', 'tree')
    value = np.zeros(1, dtype=np.float64)
    weight = np.ones(1, dtype=np.float64)
    tree.Branch('myy', value, 'myy/D')
    tree.Branch('weight', weight, 'weight/D')
    for sample in samples:
        value[0] = sample
        tree.Fill()
    tree.Write()
    file.Close()
    return path



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bin_edges_from_datahist(dh: "ROOT.RooDataHist") -> np.ndarray:
    """Extract the bin edges of the first observable from a RooDataHist."""
    obs    = dh.get()
    obs_var = obs.first()
    binning = obs_var.getBinning()
    from quickstats.interface.cppyy.vectorize import view_to_array
    return view_to_array(binning.array(), binning.numBoundaries())


def _total_entries(dh: "ROOT.RooDataHist") -> float:
    return dh.sumEntries()


def _channel_root_dataset() -> "ROOT.RooDataSet":
    """A dataset over the categories SR and CR, each with its own observable
    and two unit-weight entries."""
    channel = ROOT.RooCategory("channel", "channel")
    channel.defineType("SR", 0)
    channel.defineType("CR", 1)
    x_sr = ROOT.RooRealVar("x_SR", "x_SR", 0.0, 4.0)
    x_cr = ROOT.RooRealVar("x_CR", "x_CR", 0.0, 4.0)
    for observable in (x_sr, x_cr):
        observable.setBins(4)
    weight = ROOT.RooRealVar("weight", "weight", 1.0)
    sr_default = RooRealVar.get_default_value(x_sr)
    cr_default = RooRealVar.get_default_value(x_cr)
    arrays = {
        "x_SR": np.array([0.5, 1.5, sr_default, sr_default]),
        "x_CR": np.array([cr_default, cr_default, 1.5, 2.5]),
        "channel": np.array([0, 0, 1, 1]),
        "weight": np.ones(4),
    }
    variables = ROOT.RooArgSet(x_sr, x_cr, channel, weight)
    return RooDataSet.from_numpy(arrays, variables, weight_name="weight")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("binning", [None, [0.0, 0.25, 1.0]], ids=["default", "edges"])
def test_histogram_can_outlive_its_dataset(binning: list[float] | None) -> None:
    from tests.test_extended_model_workspace import native_ref

    x = ROOT.RooRealVar("x", "", 0.0, 1.0)
    x.setBins(2)
    variables = ROOT.RooArgSet(x)
    data = ROOT.RooDataSet("data", "", variables)
    data.add(variables)
    source_ref = native_ref(data)
    hist = RooDataSet.to_RooDataHist(data, binning)
    hist_ref = native_ref(hist)

    del data
    gc.collect()
    assert not source_ref.GetObject()
    assert hist.sumEntries() == 1.0
    del hist
    gc.collect()
    assert not hist_ref.GetObject()


class TestToRooDataHistNoBinning:
    """binning=None delegates to binnedClone with the observable's default binning."""

    NAMING_SPECS = [
        pytest.param({}, None, None, id="defaults_to_the_dataset_name"),
        pytest.param({"name": "myname", "title": "mytitle"}, "myname", "mytitle",
                     id="explicit_name_and_title"),
        pytest.param({"name": "onlyname"}, "onlyname", "onlyname",
                     id="title_defaults_to_name"),
    ]

    def test_returns_roo_datahist(self, dataset_1d):
        dh = RooDataSet.to_RooDataHist(dataset_1d)
        assert isinstance(dh, ROOT.RooDataHist)

    def test_preserves_total_entries(self, dataset_1d):
        dh = RooDataSet.to_RooDataHist(dataset_1d)
        assert _total_entries(dh) == pytest.approx(dataset_1d.sumEntries())

    @pytest.mark.parametrize("kwargs, expected_name, expected_title", NAMING_SPECS)
    def test_naming(self, dataset_1d, kwargs, expected_name, expected_title):
        """The name falls back to the dataset name and the title to the name."""
        dh = RooDataSet.to_RooDataHist(dataset_1d, **kwargs)
        assert dh.GetName()  == (expected_name or dataset_1d.GetName())
        assert dh.GetTitle() == (expected_title or dataset_1d.GetName())


class TestToRooDataHistBinningSpellings:
    """A Binning, an array, list or tuple of edges and a registered binning name select the same binning."""

    def test_explicit_bins_are_local_to_each_histogram(
        self, dataset_1d, nonuniform_binning, named_binning
    ):
        x = dataset_1d.get().find("x_ds")
        names = set(x.getBinningNames())
        default = RooRealVar.get_bin_edges(x).copy()
        edges = nonuniform_binning.bin_edges
        expected = RooDataSet.to_RooDataHist(dataset_1d, named_binning)
        first = RooDataSet.to_RooDataHist(dataset_1d, edges)
        second = RooDataSet.to_RooDataHist(dataset_1d, 5)
        repeated = RooDataSet.to_RooDataHist(dataset_1d, edges)

        assert set(x.getBinningNames()) == names
        np.testing.assert_array_equal(RooRealVar.get_bin_edges(x), default)
        np.testing.assert_allclose(_bin_edges_from_datahist(second), np.linspace(0, 1, 6))
        for hist in (first, repeated):
            np.testing.assert_allclose(_bin_edges_from_datahist(hist), edges)
            for i in range(expected.numEntries()):
                assert hist.weight(i) == expected.weight(i)

    SPELLING_SPECS = [
        pytest.param(lambda binning, name: binning, id="binning_object"),
        pytest.param(lambda binning, name: binning.bin_edges, id="numpy_edges"),
        pytest.param(lambda binning, name: binning.bin_edges.tolist(), id="edge_list"),
        pytest.param(lambda binning, name: tuple(binning.bin_edges.tolist()), id="edge_tuple"),
        pytest.param(lambda binning, name: name, id="named_binning"),
    ]

    @pytest.mark.parametrize("as_argument", SPELLING_SPECS)
    def test_every_spelling_gives_the_same_binning(
        self, dataset_1d, nonuniform_binning, named_binning, as_argument
    ):
        """Every spelling of the same non-uniform binning gives the same bin count and edges."""
        binning = as_argument(nonuniform_binning, named_binning)
        dh = RooDataSet.to_RooDataHist(dataset_1d, binning)
        assert dh.numEntries() == nonuniform_binning.nbins
        assert np.allclose(_bin_edges_from_datahist(dh), nonuniform_binning.bin_edges)

    def test_uniform_binning_object_nbins(self, dataset_1d, uniform_binning):
        dh = RooDataSet.to_RooDataHist(dataset_1d, uniform_binning)
        assert dh.numEntries() == uniform_binning.nbins

    def test_a_number_of_bins_divides_the_observable_range(self, dataset_1d, uniform_binning):
        dh = RooDataSet.to_RooDataHist(dataset_1d, uniform_binning.nbins)
        assert np.allclose(_bin_edges_from_datahist(dh), uniform_binning.bin_edges)

    def test_preserves_total_entries(self, dataset_1d, nonuniform_binning):
        dh = RooDataSet.to_RooDataHist(dataset_1d, nonuniform_binning)
        assert _total_entries(dh) == pytest.approx(dataset_1d.sumEntries())


class TestToRooDataHistWeighted:
    """Binning a weighted dataset preserves its weight total."""

    def test_the_weighted_sum_survives_the_binning(
        self, weighted_dataset_1d, nonuniform_binning
    ):
        """A non-uniform binning redistributes the entries but keeps the weight total."""
        dh = RooDataSet.to_RooDataHist(weighted_dataset_1d, nonuniform_binning)
        assert weighted_dataset_1d.sumEntries() == pytest.approx(_WEIGHT * _N_EVENTS)
        assert _total_entries(dh) == pytest.approx(_WEIGHT * _N_EVENTS)
        assert dh.numEntries() == nonuniform_binning.nbins

    def test_the_weighted_sum_survives_the_default_binning(self, weighted_dataset_1d):
        """The weight total also survives the binnedClone path."""
        dh = RooDataSet.to_RooDataHist(weighted_dataset_1d)
        assert _total_entries(dh) == pytest.approx(_WEIGHT * _N_EVENTS)


class TestToRooDataHistMultiObservable:
    """Multi-observable datasets with list-of-binnings specification."""

    def test_single_binning_broadcast_to_all_obs(
        self, dataset_2d, nonuniform_binning
    ):
        dh = RooDataSet.to_RooDataHist(dataset_2d, nonuniform_binning)
        assert isinstance(dh, ROOT.RooDataHist)
        assert dh.numEntries() == nonuniform_binning.nbins ** 2

    def test_per_observable_binning_list(self, dataset_2d, nonuniform_binning, uniform_binning):
        dh = RooDataSet.to_RooDataHist(
            dataset_2d, [nonuniform_binning, uniform_binning]
        )
        assert isinstance(dh, ROOT.RooDataHist)
        assert dh.numEntries() == nonuniform_binning.nbins * uniform_binning.nbins

    def test_length_one_list_broadcasts(self, dataset_2d, nonuniform_binning):
        dh = RooDataSet.to_RooDataHist(dataset_2d, [nonuniform_binning])
        assert dh.numEntries() == nonuniform_binning.nbins ** 2

    def test_mismatched_binning_list_raises(self, dataset_2d, nonuniform_binning):
        with pytest.raises(ValueError, match="one binning per axis"):
            RooDataSet.to_RooDataHist(
                dataset_2d,
                [nonuniform_binning, nonuniform_binning, nonuniform_binning],
            )


@pytest.fixture
def channel_dataset() -> RooDataSet:
    """The wrapper of the dataset from ``_channel_root_dataset``. The ROOT
    dataset itself is freed when the fixture returns."""
    return RooDataSet(_channel_root_dataset())

class TestRooDataSet:

    def test_from_numpy(self):
        """A categorised set of arrays becomes a dataset, minus the blinded events."""
        arrays = {
            'a': np.random.rand(300),
            'b': np.random.rand(300),
            'c': np.random.rand(300),
            'cat': np.random.choice([0, 1, 2], 300)
        }

        cat = ROOT.RooCategory('cat', 'cat')
        cat.defineType('cat_a', 0)
        cat.defineType('cat_b', 1)
        cat.defineType('cat_c', 2)
        var_a = ROOT.RooRealVar('a', 'a', 1)
        var_a.setRange(0, 1.5)
        var_a.setBins(15)
        var_b = ROOT.RooRealVar('b', 'b', 1)
        var_b.setRange(0, 1.5)
        var_b.setBins(15)
        var_c = ROOT.RooRealVar('c', 'c', 1)
        var_c.setRange(0, 1.5)
        var_c.setBins(15)
        cat_data = arrays['cat']
        arrays['a'][cat_data != 0] = RooRealVar.get_default_value(var_a)
        arrays['b'][cat_data != 1] = RooRealVar.get_default_value(var_b)
        arrays['c'][cat_data != 2] = RooRealVar.get_default_value(var_c)
        variables = ROOT.RooArgSet(var_a, var_b, var_c, cat)
        dataset = RooDataSet.from_numpy(arrays, variables, apply_ghost=True,
                                        blind_condition=lambda x: (x > 0.2) & (x < 0.8))
        assert 0 < dataset.numEntries() < 300

    def test_counting_dataset(self):
        """A counting dataset holds the count as its total weight."""
        observable = ROOT.RooRealVar('myy_count', 'myy', 1)
        observable.setRange(120, 130)
        dataset = RooDataSet.from_counting(23, observable=observable)
        assert dataset.sumEntries() == pytest.approx(23.)

    def test_txt_dataset(self, txt_file, observable):
        """A single-column text file becomes an unweighted dataset."""
        dataset = RooDataSet.from_txt(txt_file, observable)
        assert dataset.numEntries() == _N_EVENTS
        assert dataset.sumEntries() == pytest.approx(float(_N_EVENTS))

    def test_txt_dataset_blinds_the_signal_region(self, txt_file, observable):
        """A blind condition leaves the events it selects out of the dataset."""
        dataset = RooDataSet.from_txt(txt_file, observable, apply_ghost=True,
                                      blind_condition=lambda x: x > _BLIND_ABOVE)
        assert dataset.numEntries() > 0
        assert dataset.sumEntries() < float(_N_EVENTS)

    def test_missing_txt_file_raises(self, tmp_path, observable):
        """An absent text file is rejected instead of yielding an empty dataset."""
        with pytest.raises(FileNotFoundError):
            RooDataSet.from_txt(str(tmp_path / 'absent.txt'), observable)

    def test_ntuple_dataset(self, ntuple_file, observable):
        """An observable branch becomes a dataset of the same length."""
        dataset = RooDataSet.from_ntuples(ntuple_file, observable, treename='tree',
                                          observable_branchname='myy')
        assert dataset.numEntries() == _N_EVENTS

    def test_ntuple_dataset_blinds_the_signal_region(self, ntuple_file, observable):
        """A blind condition leaves the events it selects out of the dataset."""
        dataset = RooDataSet.from_ntuples(ntuple_file, observable, treename='tree',
                                          observable_branchname='myy',
                                          blind_condition=lambda x: x > _BLIND_ABOVE)
        assert dataset.numEntries() > 0
        assert dataset.sumEntries() < float(_N_EVENTS)

    def test_bin_dataset(self, observable, samples):
        """Binning a dataset gives one entry per observable bin and conserves weight."""
        weight = ROOT.RooRealVar('weight', 'weight', 1)
        variables = ROOT.RooArgSet(observable, weight)
        dataset = RooDataSet.from_numpy({'myy': samples, 'weight': np.ones(_N_EVENTS)},
                                        variables, weight_name='weight')
        binned_dataset = RooDataSet.bin_dataset(dataset)
        assert binned_dataset.numEntries() == _OBS_NBINS
        assert binned_dataset.sumEntries() == pytest.approx(dataset.sumEntries(), abs=1e-7)

    def test_bin_unweighted_dataset(self, observable, samples):
        """Binning a dataset without a weight variable counts its events."""
        dataset = RooDataSet.from_numpy({'myy': samples}, ROOT.RooArgSet(observable))
        binned_dataset = RooDataSet.bin_dataset(dataset)
        assert binned_dataset.numEntries() == _OBS_NBINS
        assert binned_dataset.sumEntries() == pytest.approx(_N_EVENTS)

    def test_to_TH1_counts_the_events(self, observable, samples):
        """Each histogram bin holds the number of events in its observable range."""
        dataset = RooDataSet.from_numpy({'myy': samples}, ROOT.RooArgSet(observable))
        hist = RooDataSet.to_TH1(dataset, 'hist_myy')
        counts, _ = np.histogram(samples, bins=_OBS_NBINS, range=(_OBS_LO, _OBS_HI))
        contents = [hist.GetBinContent(i + 1) for i in range(_OBS_NBINS)]
        np.testing.assert_array_equal(contents, counts)


class TestFromRooDataHist:
    """Conversion preserves bin weights and releases temporary objects."""

    def test_no_shared_observable_raises(self) -> None:
        x = ROOT.RooRealVar("x", "", 0.0, 2.0)
        y = ROOT.RooRealVar("y", "", 0.0, 2.0)
        pdf = ROOT.RooGaussian(
            "pdf", "", x, ROOT.RooFit.RooConst(1), ROOT.RooFit.RooConst(1)
        )
        hist = ROOT.RooDataHist("hist", "", ROOT.RooArgSet(y))
        with pytest.raises(ReferenceError):
            RooDataSet.from_RooDataHist(hist, pdf)

    def test_dataset_can_outlive_its_histogram(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.test_extended_model_workspace import native_ref

        x = ROOT.RooRealVar("x", "", 0.0, 2.0)
        x.setBins(2)
        pdf = ROOT.RooGaussian(
            "pdf", "", x, ROOT.RooFit.RooConst(1), ROOT.RooFit.RooConst(1)
        )
        get_observables = pdf.getObservables
        selections = []

        def track_observables(data: ROOT.RooAbsData) -> ROOT.RooArgSet:
            selection = get_observables(data)
            selections.append(native_ref(selection))
            return selection

        monkeypatch.setattr(pdf, "getObservables", track_observables)
        variables = ROOT.RooArgSet(x)
        hist = ROOT.RooDataHist("hist", "", variables)
        for index, weight in enumerate((3.0, 7.0)):
            x.setBin(index)
            hist.add(variables, weight)
        hist_ref = native_ref(hist)
        dataset = RooDataSet.from_RooDataHist(hist, pdf)
        dataset_ref = native_ref(dataset)

        del hist
        gc.collect()
        assert not hist_ref.GetObject()
        assert selections and all(not ref.GetObject() for ref in selections)
        assert x.__python_owns__
        assert dataset.sumEntries() == 10.0
        for index, weight in enumerate((3.0, 7.0)):
            assert dataset.get(index).getRealValue("x") == index + 0.5
            assert dataset.weight() == weight
        del dataset
        gc.collect()
        assert not dataset_ref.GetObject()

    def test_each_category_keeps_its_yield(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.test_extended_model_workspace import native_ref

        category_refs = []
        get_map = RooDataSet.get_dataset_map

        def track_datasets(datasets: dict[str, ROOT.RooDataSet]) -> Any:
            category_refs.extend(native_ref(data) for data in datasets.values())
            return get_map(datasets)

        monkeypatch.setattr(RooDataSet, "get_dataset_map", staticmethod(track_datasets))

        x = ROOT.RooRealVar("x", "", 0, 10)
        x.setBins(5)
        channel = ROOT.RooCategory("channel", "")
        for label in ("SR", "CR"):
            channel.defineType(label)
        pdf = ROOT.RooSimultaneous("simPdf", "", channel)
        gaussians = [ROOT.RooGaussian(f"g_{label}", "", x, ROOT.RooFit.RooConst(5),
                                      ROOT.RooFit.RooConst(2)) for label in ("SR", "CR")]
        for label, gaussian in zip(("SR", "CR"), gaussians):
            pdf.addPdf(gaussian, label)
        binned = ROOT.RooDataHist("binned", "", ROOT.RooArgSet(x, channel))
        for label, weight in (("SR", 3.0), ("CR", 7.0)):
            channel.setLabel(label)
            x.setVal(5.0)
            binned.add(ROOT.RooArgSet(x, channel), weight)
        dataset = RooDataSet.from_RooDataHist(binned, pdf)
        gc.collect()
        assert len(category_refs) == 2
        assert all(not ref.GetObject() for ref in category_refs)
        assert dataset.sumEntries("channel==channel::SR") == 3.0
        assert dataset.sumEntries("channel==channel::CR") == 7.0


class TestCategoryDistributions:

    def test_merging_sums_the_categories(self, channel_dataset):
        merged = channel_dataset.get_category_distributions(["SR", "CR"], merge=True)
        np.testing.assert_array_equal(merged["x"], [0.5, 1.5, 2.5, 3.5])
        np.testing.assert_array_equal(merged["y"], [1.0, 2.0, 1.0, 0.0])

    def test_merging_no_categories_raises(self, channel_dataset):
        with pytest.raises(ValueError, match="no category distributions to merge"):
            channel_dataset.get_category_distributions([], merge=True)


class TestCategoryLabels:

    def test_the_category_map_is_keyed_by_python_strings(self, channel_dataset):
        assert sorted(channel_dataset.category_map) == ["CR", "SR"]
        assert all(type(label) is str for label in channel_dataset.category_map)

    def test_the_category_wrapper_holds_python_strings(self, channel_dataset):
        labels = channel_dataset.category.category_labels
        assert labels == ["SR", "CR"]
        assert all(type(label) is str for label in labels)

    def test_split_categories_are_keyed_by_python_strings(self):
        split = RooDataSet.to_numpy(_channel_root_dataset(), split_category=True)
        assert sorted(split) == ["CR", "SR"]
        assert all(type(label) is str for label in split)

    def test_to_pandas_labels_each_entry(self):
        dataframe = RooDataSet.to_pandas(_channel_root_dataset())
        assert dataframe["category_label"].tolist() == ["SR", "SR", "CR", "CR"]

    def test_new_rebuilds_the_categories(self, channel_dataset):
        dataset = channel_dataset.new()
        category = dataset.get().find("channel")
        assert sorted(str(state.first) for state in category) == ["CR", "SR"]
        assert dataset.numEntries() == 4
