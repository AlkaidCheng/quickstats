"""The Helvetica clones ROOT installs are registered with matplotlib."""
import sys

import pytest
from matplotlib import font_manager

from quickstats.core.root_specs import get_rootsys
from quickstats.plots.core import register_root_fonts

FONT_FILES = ('FreeSans.otf', 'FreeSansBoldOblique.otf', 'arial.ttf',
              'texgyreheros-bolditalic.otf', 'texgyreheros-regular.otf')


@pytest.fixture
def registered(monkeypatch):
    """The files handed to matplotlib, recorded instead of registered."""
    calls = []
    monkeypatch.setattr(font_manager.fontManager, 'addfont', calls.append)
    get_rootsys.cache_clear()
    yield calls
    get_rootsys.cache_clear()


def _font_dir(root):
    directory = root / 'fonts'
    directory.mkdir()
    for name in FONT_FILES:
        (directory / name).touch()
    return directory


class TestRegisterRootFonts:

    def test_the_rootsys_fonts_are_registered(self, tmp_path, monkeypatch, registered):
        directory = _font_dir(tmp_path)
        monkeypatch.setenv('ROOTSYS', str(tmp_path))
        expected = [str(directory / name) for name in FONT_FILES if name != 'arial.ttf']
        assert register_root_fonts() == expected
        assert registered == expected

    def test_the_python_prefix_holds_them_without_rootsys(self, tmp_path, monkeypatch,
                                                         registered):
        directory = _font_dir(tmp_path)
        monkeypatch.delenv('ROOTSYS', raising=False)
        monkeypatch.setattr(sys, 'prefix', str(tmp_path))
        assert register_root_fonts()[0] == str(directory / 'FreeSans.otf')

    def test_no_font_directory_registers_nothing(self, tmp_path, monkeypatch, registered):
        monkeypatch.delenv('ROOTSYS', raising=False)
        monkeypatch.setattr(sys, 'prefix', str(tmp_path))
        assert register_root_fonts() == []
        assert registered == []
