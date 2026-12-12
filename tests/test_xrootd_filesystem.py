"""
Tests for quickstats/interface/xrootd/filesystem.py
"""

import pytest

pytest.importorskip("XRootD", reason="the XRootD Python bindings are not installed")

import quickstats.interface.kerberos as kerberos  # noqa: E402
from quickstats.interface.xrootd.filesystem import FileSystem  # noqa: E402


def test_missing_cern_ticket_lists_the_available_principals(monkeypatch, capsys):
    monkeypatch.setattr(kerberos, "list_service_principals",
                        lambda: ["krbtgt/EXAMPLE.ORG@EXAMPLE.ORG"])
    FileSystem("root://eosuser.cern.ch/")
    output = capsys.readouterr().out
    assert "No kerberos ticket found for CERN.CH" in output
    assert "krbtgt/EXAMPLE.ORG@EXAMPLE.ORG" in output
