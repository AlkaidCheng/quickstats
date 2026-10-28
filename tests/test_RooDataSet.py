import numpy as np
import pytest

from quickstats.interface.root import RooDataSet, RooRealVar

ROOT = pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

_N_EVENTS = 500
_OBS_LO, _OBS_HI = 105., 160.
_OBS_NBINS = 55
_BLIND_ABOVE = 120.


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


class TestFromRooDataHist:
    """A binned dataset over several categories converts to a weighted
    dataset that keeps the yield of each category."""

    def test_each_category_keeps_its_yield(self):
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
        yields = {}
        for label in ("SR", "CR"):
            selection = dataset.reduce(f"channel==channel::{label}")
            yields[label] = selection.sumEntries()
        assert yields == {"SR": 3.0, "CR": 7.0}
