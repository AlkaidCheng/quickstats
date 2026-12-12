from quickstats.utils.path_utils import has_scheme, resolve_paths


def test_resolve_paths_expands_local_wildcards(tmp_path):
    for name in ("a.root", "b.root", "c.txt"):
        (tmp_path / name).touch()
    paths = resolve_paths(str(tmp_path / "*.root"))
    assert sorted(paths) == [str(tmp_path / "a.root"), str(tmp_path / "b.root")]


def test_has_scheme_detects_a_uri_scheme():
    assert has_scheme("root://eosuser.cern.ch//eos/user/data.root")
    assert not has_scheme("data/data.root")
