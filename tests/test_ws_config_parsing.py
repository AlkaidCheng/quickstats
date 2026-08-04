"""Tests for the workspace modifier's config source parsing.

The XML workspace tools read a non-XML config source through one generic
parse_config_file (backed by load_data_file), so every supported
serialization format works and the format-specific parse methods are gone.
"""
import pytest

from quickstats.components.workspaces import XMLWSModifier


def _modifier(source):
    return XMLWSModifier(source, unlimited_stack=False)


class TestModifierConfigParsing:

    def test_dict_source(self):
        modifier = _modifier({'input_file': 'in.root', 'output_file': 'out.root'})
        assert modifier.config['input_file'] == 'in.root'

    @pytest.mark.parametrize('name, content', [
        ('config.json', '{"input_file": "in.root", "output_file": "out.root"}'),
        ('config.yaml', 'input_file: in.root\noutput_file: out.root\n'),
        ('config.yml', 'input_file: in.root\noutput_file: out.root\n'),
        ('config.toml', 'input_file = "in.root"\noutput_file = "out.root"\n'),
    ])
    def test_serialized_config_files(self, tmp_path, name, content):
        path = tmp_path / name
        path.write_text(content)
        modifier = _modifier(str(path))
        assert modifier.config['input_file'] == 'in.root'
        assert modifier.config['output_file'] == 'out.root'

    def test_unsupported_format_raises(self, tmp_path):
        path = tmp_path / 'config.ini'
        path.write_text('[section]\n')
        with pytest.raises(ValueError, match='unsupported data file format'):
            _modifier(str(path))

    def test_format_specific_methods_are_gone(self):
        assert not hasattr(XMLWSModifier, 'parse_config_json')
        assert not hasattr(XMLWSModifier, 'parse_config_yaml')
