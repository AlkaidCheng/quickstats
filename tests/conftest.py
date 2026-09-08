"""Shared fixtures for the test suites."""

import sys

import pytest


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every matplotlib figure a test leaves open.

    The figures a plot test draws would otherwise accumulate across the
    session. Suites that never import matplotlib are unaffected: the
    fixture only acts when ``matplotlib.pyplot`` is already loaded.
    """
    yield
    plt = sys.modules.get('matplotlib.pyplot')
    if plt is not None:
        plt.close('all')
