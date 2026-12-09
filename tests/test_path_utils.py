from quickstats.utils.path_utils import resolve_paths


def test_resolve_paths_expands_local_wildcards(tmp_path):
    for name in ("a.root", "b.root", "c.txt"):
        (tmp_path / name).touch()
    paths = resolve_paths(str(tmp_path / "*.root"))
    assert sorted(paths) == [str(tmp_path / "a.root"), str(tmp_path / "b.root")]
