"""Tests for the serialized data file loading helpers."""
import pathlib

import pytest

from quickstats.utils.serialization_utils import load_data_file


EXPECTED = {'name': 'analysis', 'threshold': 0.5, 'channels': ['bb', 'tautau']}


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content)
    return str(path)


class TestLoadDataFile:

    def test_json(self, tmp_path):
        path = _write(
            tmp_path, 'data.json',
            '{"name": "analysis", "threshold": 0.5, "channels": ["bb", "tautau"]}'
        )
        assert load_data_file(path) == EXPECTED

    @pytest.mark.parametrize('name', ['data.yaml', 'data.yml'])
    def test_yaml(self, tmp_path, name):
        path = _write(
            tmp_path, name,
            "name: analysis\nthreshold: 0.5\nchannels: [bb, tautau]\n"
        )
        assert load_data_file(path) == EXPECTED

    def test_toml(self, tmp_path):
        path = _write(
            tmp_path, 'data.toml',
            'name = "analysis"\nthreshold = 0.5\nchannels = ["bb", "tautau"]\n'
        )
        assert load_data_file(path) == EXPECTED

    def test_uppercase_extension(self, tmp_path):
        path = _write(tmp_path, 'data.JSON', '{"name": "analysis"}')
        assert load_data_file(path) == {'name': 'analysis'}

    def test_pathlike_input(self, tmp_path):
        path = _write(tmp_path, 'data.json', '{"name": "analysis"}')
        assert load_data_file(pathlib.Path(path)) == {'name': 'analysis'}

    def test_fmt_overrides_the_extension(self, tmp_path):
        path = _write(tmp_path, 'data.txt', '{"name": "analysis"}')
        assert load_data_file(path, fmt='json') == {'name': 'analysis'}
        assert load_data_file(path, fmt='.json') == {'name': 'analysis'}

    def test_unsupported_extension_raises(self, tmp_path):
        path = _write(tmp_path, 'data.ini', '[section]\n')
        with pytest.raises(ValueError, match='unsupported data file format'):
            load_data_file(path)

    def test_missing_extension_raises(self, tmp_path):
        path = _write(tmp_path, 'data', '{}')
        with pytest.raises(ValueError, match='cannot detect'):
            load_data_file(path)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_data_file(str(tmp_path / 'absent.yaml'))

    def test_broken_content_raises_with_context(self, tmp_path):
        path = _write(tmp_path, 'data.json', '{broken')
        with pytest.raises(ValueError, match='failed to parse') as excinfo:
            load_data_file(path)
        assert excinfo.value.__cause__ is not None


class TestParseConfig:
    """parse_config delegates path sources to load_data_file, so YAML and
    TOML configs work and an undetectable format raises."""

    def test_none_and_dict_passthrough(self):
        from quickstats.utils.common_utils import parse_config
        assert parse_config() == {}
        assert parse_config({'a': 1}) == {'a': 1}

    def test_json_path(self, tmp_path):
        from quickstats.utils.common_utils import parse_config
        path = _write(tmp_path, 'config.json', '{"a": 1}')
        assert parse_config(path) == {'a': 1}

    def test_yaml_path(self, tmp_path):
        from quickstats.utils.common_utils import parse_config
        path = _write(tmp_path, 'config.yaml', 'a: 1\n')
        assert parse_config(path) == {'a': 1}

    def test_extensionless_path_raises(self, tmp_path):
        from quickstats.utils.common_utils import parse_config
        path = _write(tmp_path, 'config', '{"a": 1}')
        with pytest.raises(ValueError, match='cannot detect'):
            parse_config(path)


class TestConfigFileRead:
    """ConfigFile.read resolves the format through load_data_file (gaining
    TOML) and keeps its +include expansion and error wrapping."""

    def test_json_and_yaml(self, tmp_path):
        from quickstats.core.configuration import ConfigFile
        json_path = _write(tmp_path, 'config.json', '{"a": 1}')
        yaml_path = _write(tmp_path, 'config.yaml', 'a: 1\n')
        assert ConfigFile.read(json_path) == {'a': 1}
        assert ConfigFile.read(yaml_path) == {'a': 1}

    def test_toml(self, tmp_path):
        from quickstats.core.configuration import ConfigFile
        path = _write(tmp_path, 'config.toml', 'a = 1\n')
        assert ConfigFile.read(path) == {'a': 1}

    def test_include_expansion(self, tmp_path):
        from quickstats.core.configuration import ConfigFile
        _write(tmp_path, 'base.yaml', 'b: 2\n')
        path = _write(tmp_path, 'config.yaml', '"+include": base.yaml\na: 1\n')
        assert ConfigFile.read(path) == {'b': 2, 'a': 1}

    def test_unsupported_extension_wrapped_as_oserror(self, tmp_path):
        from quickstats.core.configuration import ConfigFile
        path = _write(tmp_path, 'config.ini', '[s]\n')
        with pytest.raises(OSError, match='Error reading file'):
            ConfigFile.read(path)
