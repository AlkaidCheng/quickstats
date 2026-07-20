"""Tests for ToyLimitCalculator.save() -- the JSON export.

save() was dead-on-arrival: it read self.coarse_result / self.one_point_result
(never initialised, so AttributeError) and opened its output files in read mode
(json.dump then failed / FileNotFoundError). These exercise it without a
workspace or ROOT by building the object with object.__new__ and stubbing the
ROOT-only serializer.
"""
import json
import types

from quickstats.components.toy_limit_calculator import ToyLimitCalculator


def _stub_calc(**results):
    """A ToyLimitCalculator with save()'s dependencies set, no workspace/ROOT."""
    calc = object.__new__(ToyLimitCalculator)
    calc.stdout = types.SimpleNamespace(info=lambda *a, **k: None,
                                        warning=lambda *a, **k: None)
    calc.result = results.get("result")
    calc.coarse_result = results.get("coarse_result")
    calc.one_point_result = results.get("one_point_result", {})
    calc.scan_result_to_dict = lambda scan_result: {"limits": {"obs": 1.0}, "data": {}}
    return calc


def test_save_writes_the_fine_scan_json(tmp_path):
    # the reported breakage: a read-mode open cannot be json.dump'd into
    calc = _stub_calc(result=object())
    out = tmp_path / "toy_limit_result.json"
    calc.save(str(out))
    assert out.exists()
    assert json.loads(out.read_text()) == {"limits": {"obs": 1.0}, "data": {}}


def test_coarse_result_filename_has_no_double_extension(tmp_path):
    calc = _stub_calc(result=object(), coarse_result=object())
    calc.save(str(tmp_path / "toy_limit_result.json"))
    assert (tmp_path / "toy_limit_result_coarse.json").exists()
    assert not (tmp_path / "toy_limit_result.json_coarse.json").exists()


def test_one_point_results_each_get_a_file(tmp_path):
    calc = _stub_calc(result=object(), one_point_result={1.5: object()})
    calc.save(str(tmp_path / "toy_limit_result.json"))
    one_point = [p.name for p in tmp_path.glob("toy_limit_result_*.json")]
    assert len(one_point) == 1
    assert one_point[0].startswith("toy_limit_result_")


def test_no_result_warns_and_writes_nothing(tmp_path):
    calc = _stub_calc()  # result=None, coarse=None, one_point={}
    out = tmp_path / "toy_limit_result.json"
    calc.save(str(out))
    assert not out.exists()


class _FakeScan:
    """A stand-in whose GetExpectedUpperLimit echoes its quantile, so the dict
    reveals which quantile each band read."""

    def UpperLimit(self):
        return 99.0

    def GetExpectedUpperLimit(self, quantile):
        return float(quantile)

    def ArraySize(self):
        return 0


def test_scan_result_to_dict_reads_each_bands_own_quantile():
    # the -2 band must read quantile -2 (a copy-paste once read -1 for it),
    # affecting every serialised result and display_limits
    limits = ToyLimitCalculator.scan_result_to_dict(_FakeScan())["limits"]
    assert limits == {"obs": 99.0, 0: 0.0, 1: 1.0, 2: 2.0, -1: -1.0, -2: -2.0}
