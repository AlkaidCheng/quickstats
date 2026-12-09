import pytest

pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

from quickstats.concurrent import ParameterisedAsymptoticCLs  # noqa: E402


def test_default_config(tmp_path):
    input_path = tmp_path / "ws.root"
    input_path.touch()
    runner = ParameterisedAsymptoticCLs(
        str(input_path), param_expr="kl=1", outdir=str(tmp_path / "output"),
        verbosity="WARNING",
    )
    kwarg_set, _ = runner.prepare_task_inputs()
    assert [kwargs["config"] for kwargs in kwarg_set] == [{"fix_param": "kl=1.0"}]
