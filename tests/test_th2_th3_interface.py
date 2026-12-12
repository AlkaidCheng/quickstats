"""Unit tests for the bin arrays of quickstats.interface.root.TH1, TH2 and TH3:
the content type of TH2 and TH3, and the axis arrays of integer histograms."""
import uuid

import numpy as np
import pytest

ROOT = pytest.importorskip('ROOT', reason='ROOT is not available in this environment')

from quickstats.interface.root import TH1, TH2  # noqa: E402
from quickstats.interface.root.TH3 import TH3  # noqa: E402


def _histogram(cls, ndim):
    """A histogram with 3 x bins on [0, 1.5], 2 bins on [0, 1] along y and z,
    and one entry in the first bin."""
    axes = [(3, 0.0, 1.5), (2, 0.0, 1.0), (2, 0.0, 1.0)][:ndim]
    h = cls(uuid.uuid4().hex, '', *[value for axis in axes for value in axis])
    h.SetDirectory(0)
    h.Fill(*[0.3] * ndim)
    return h


@pytest.mark.parametrize('wrapper, cls, ndim', [(TH2, 'TH2F', 2), (TH3, 'TH3F', 3)])
class TestBinContentArray:

    def test_contents_in_the_requested_type(self, wrapper, cls, ndim):
        h = _histogram(getattr(ROOT, cls), ndim)
        content = wrapper.GetBinContentArray(h)
        assert content.dtype == np.float64
        assert content.sum() == 1.0
        assert wrapper.GetBinContentArray(h, 'float').dtype == np.float32

    def test_an_unsupported_type_raises(self, wrapper, cls, ndim):
        h = _histogram(getattr(ROOT, cls), ndim)
        with pytest.raises(ValueError, match='unsupported dtype "long double"'):
            wrapper.GetBinContentArray(h, 'long double')


@pytest.mark.parametrize('make_wrapper, cls, ndim, low_edges', [
    (lambda h: TH1(h, dtype='int'), 'TH1I', 1, [0.0, 0.5, 1.0, 1.5]),
    (TH2, 'TH2I', 2, [0.0, 0.5, 1.0]),
    (TH3, 'TH3I', 3, [0.0, 0.5, 1.0]),
])
def test_axes_of_an_integer_histogram(make_wrapper, cls, ndim, low_edges):
    """The axis arrays keep their fractional values when the contents are integers."""
    wrapper = make_wrapper(_histogram(getattr(ROOT, cls), ndim))
    prefix = 'bin' if ndim == 1 else 'x_bin'
    np.testing.assert_array_equal(getattr(wrapper, f'{prefix}_center'), [0.25, 0.75, 1.25])
    np.testing.assert_array_equal(getattr(wrapper, f'{prefix}_width'), [0.5, 0.5, 0.5])
    np.testing.assert_array_equal(getattr(wrapper, f'{prefix}_low_edge'), low_edges)
