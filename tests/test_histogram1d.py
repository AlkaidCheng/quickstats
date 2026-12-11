"""Unit tests for quickstats.concepts.Histogram1D: the arithmetic error
propagation, the comparison modes and the reference value a mode gives for a
histogram compared with itself, the raw data behind a mask and the mask a
second call replaces; and for the mask of a StackedHistogram, which its
members share."""
import numpy as np
import pytest

from quickstats.concepts import Histogram1D, StackedHistogram
from quickstats.maths.histograms import BinErrorMode, HistComparisonMode


def _hist(content, errors=None):
    content = np.asarray(content, dtype=float)
    return Histogram1D(bin_content=content, bin_edges=np.arange(content.size + 1, dtype=float),
                       bin_errors=errors, error_mode='sumw2')


def _counts(content):
    return Histogram1D(bin_content=np.asarray(content), bin_edges=np.arange(len(content) + 1, dtype=float))


class TestDivisionErrors:
    """sigma(a / b)^2 = (a / b)^2 * ((sigma_a / a)^2 + (sigma_b / b)^2)."""

    @pytest.mark.parametrize('a, sa, b, sb', [
        (4.0, 0.2, 2.0, 0.0),
        (4.0, 0.0, 2.0, 0.2),
        (1.0, 0.1, 4.0, 0.3),
        (30.0, 5.0, 100.0, 10.0),
    ])
    def test_the_propagated_error(self, a, sa, b, sb):
        ratio = _hist([a], [sa] if sa else None) / _hist([b], [sb] if sb else None)
        expected = (a / b) * np.hypot(sa / a, sb / b)
        assert ratio.bin_content == pytest.approx([a / b])
        assert ratio.bin_errors[0] == pytest.approx([expected])
        assert ratio.bin_errors[1] == pytest.approx([expected])

    def test_asymmetric_errors_propagate_side_by_side(self):
        ratio = _hist([4.0], [[0.2], [0.4]]) / _hist([2.0], [[0.1], [0.3]])
        assert ratio.bin_errors[0] == pytest.approx([2.0 * np.hypot(0.2 / 4, 0.1 / 2)])
        assert ratio.bin_errors[1] == pytest.approx([2.0 * np.hypot(0.4 / 4, 0.3 / 2)])

    def test_a_reversed_division_uses_the_same_formula(self):
        # 8 / hist: sigma = 8 * sigma_b / b^2
        ratio = 8.0 / _hist([2.0], [0.2])
        assert ratio.bin_content == pytest.approx([4.0])
        assert ratio.bin_errors[0] == pytest.approx([8.0 * 0.2 / 4.0])

    def test_no_errors_on_either_side_gives_none(self):
        assert (_hist([4.0]) / _hist([2.0])).bin_errors is None




class TestAdditionErrors:
    def test_the_operands_keep_their_errors(self):
        a = _hist([2.5, 5.5], [0.4, 0.3])
        b = _hist([1.5, 2.5])
        b.mask([False, True])
        a + b
        b + a
        assert a.bin_errors[0] == pytest.approx([0.4, 0.3])


class TestSubtractionErrors:
    """a - b adds the variances of a and b: the bin content of a Poisson
    count histogram, the squared errors of any other."""

    def test_counts_minus_counts(self):
        difference = _counts([2, 5]) - _counts([1, 2])
        assert difference.error_mode == BinErrorMode.SUMW2 and difference.is_weighted()
        assert difference.bin_content == pytest.approx([1, 3])
        assert difference.bin_errors[0] == pytest.approx(np.sqrt([3, 7]))
        assert difference.bin_errors[1] == pytest.approx(np.sqrt([3, 7]))

    def test_counts_minus_weighted(self):
        difference = _counts([4]) - _hist([1.5], [0.5])
        assert difference.bin_errors[0] == pytest.approx([np.sqrt(4.25)])
        assert difference.bin_errors[1] == pytest.approx([np.sqrt(4.25)])

    def test_asymmetric_errors_pair_across(self):
        difference = _hist([2.5], [[0.4], [0.8]]) - _hist([1.5], [[0.1], [0.5]])
        assert difference.bin_errors[0] == pytest.approx([np.hypot(0.4, 0.5)])
        assert difference.bin_errors[1] == pytest.approx([np.hypot(0.8, 0.1)])

    def test_a_constant_keeps_the_errors(self):
        a = _counts([2, 5])
        shifted = a - 1
        assert shifted.bin_content == pytest.approx([1, 4])
        assert shifted.bin_errors[0] == pytest.approx(a.bin_errors[0])
        assert shifted.bin_errors[1] == pytest.approx(a.bin_errors[1])

    def test_in_place_subtraction_matches(self):
        a, b = _counts([2, 5]), _counts([1, 2])
        expected = a - b
        a -= b
        assert a.error_mode == BinErrorMode.SUMW2
        assert a.bin_content == pytest.approx(expected.bin_content)
        assert a.bin_errors[0] == pytest.approx(expected.bin_errors[0])
        assert a.bin_errors[1] == pytest.approx(expected.bin_errors[1])

    def test_scaling_a_difference_scales_its_errors(self):
        difference = _counts([2, 5]) - _counts([1, 2])
        doubled = difference * 2
        assert doubled.bin_errors[0] == pytest.approx(2 * difference.bin_errors[0])
        assert doubled.bin_errors[1] == pytest.approx(2 * difference.bin_errors[1])


class TestCompare:

    @pytest.mark.parametrize('mode', ['ratio', 'RATIO', HistComparisonMode.RATIO, 0])
    def test_the_ratio_forms(self, mode):
        assert _hist([2, 4]).compare(_hist([1, 2]), mode).bin_content == pytest.approx([2, 2])

    @pytest.mark.parametrize('mode', ['difference', 'diff', HistComparisonMode.DIFFERENCE, 1])
    def test_the_difference_forms(self, mode):
        assert _hist([2, 4]).compare(_hist([1, 2]), mode).bin_content == pytest.approx([1, 2])

    def test_a_callable_of_the_two_histograms(self):
        result = _hist([2, 4]).compare(_hist([1, 2]), lambda t, r: (t - r) / r)
        assert isinstance(result, Histogram1D)
        assert result.bin_content == pytest.approx([1, 1])

    def test_a_callable_must_return_a_histogram(self):
        with pytest.raises(TypeError, match='must return a Histogram1D'):
            _hist([2, 4]).compare(_hist([1, 2]), lambda t, r: t.bin_content)

    def test_an_unknown_mode_raises(self):
        with pytest.raises(ValueError, match='HistComparisonMode'):
            _hist([2, 4]).compare(_hist([1, 2]), 'residual')


class TestComparisonReferenceValue:

    @pytest.mark.parametrize('mode, expected', [
        ('ratio', 1.0), ('difference', 0.0), ('diff', 0.0),
        (HistComparisonMode.RATIO, 1.0),
        (lambda t, r: (t - r) / r, 0.0),
        (lambda t, r: 100 * t / r, 100.0),
    ])
    def test_a_constant_is_returned(self, mode, expected):
        assert _hist([3, 5, 7]).comparison_reference_value(mode) == expected

    def test_none_when_the_mode_gives_no_constant(self):
        assert _hist([3, 5, 7]).comparison_reference_value(lambda t, r: t - 0.5 * r) is None

    def test_none_when_the_comparison_fails(self):
        assert _hist([3, 5]).comparison_reference_value('residual') is None
        assert _hist([3, 5]).comparison_reference_value(lambda t, r: 1 / 0) is None

    def test_empty_and_masked_bins_are_left_out(self):
        # a zero bin gives no finite self-ratio and does not spoil the constant
        assert _hist([0, 5, 7]).comparison_reference_value('ratio') == 1.0
        assert _hist([0, 0]).comparison_reference_value('ratio') is None
        masked = _hist([3, 5, 7])
        masked.mask([0.5, 1.5])
        assert masked.comparison_reference_value('ratio') == 1.0


class TestRawData:
    """bin_content_raw and bin_errors_raw read the data as it was before a
    mask was applied; without a mask they read the data itself."""

    def test_masked_bins_keep_their_raw_values(self):
        hist = _hist([3, 5, 7], errors=[1, 2, 3])
        hist.mask([1, 2])
        assert hist.bin_content == pytest.approx([3, 0, 7])
        assert hist.bin_content_raw == pytest.approx([3, 5, 7])
        assert hist.bin_errors[0] == pytest.approx([1, 0, 3])
        assert hist.bin_errors_raw[0] == pytest.approx([1, 2, 3])

    def test_without_a_mask_they_read_the_data(self):
        hist = _hist([3, 5, 7], errors=[1, 2, 3])
        assert hist.bin_content_raw == pytest.approx(hist.bin_content)
        assert hist.bin_errors_raw[1] == pytest.approx(hist.bin_errors[1])

    def test_they_return_copies(self):
        hist = _hist([3, 5, 7], errors=[1, 2, 3])
        hist.mask([1, 2])
        hist.bin_content_raw[:] = 0
        hist.bin_errors_raw[0][:] = 0
        assert hist.bin_content_raw == pytest.approx([3, 5, 7])
        assert hist.bin_errors_raw[0] == pytest.approx([1, 2, 3])


class TestRemask:
    """Masking an already masked histogram replaces the mask: the new
    condition alone, evaluated on the data before any mask, selects the
    masked bins; the raw data is never written, and unmasking restores it."""

    @staticmethod
    def _twice_masked():
        hist = _hist([1, 2, 3, 4, 5], errors=[0.1, 0.2, 0.3, 0.4, 0.5])
        hist.mask((0.5, 2.5))
        hist.mask((2.5, 4.5))
        return hist

    def test_a_second_mask_replaces_the_first(self):
        hist = self._twice_masked()
        assert hist.bin_mask.tolist() == [False, False, False, True, False]
        assert hist.bin_content == pytest.approx([1, 2, 3, 0, 5])
        assert hist.bin_errors[0] == pytest.approx([0.1, 0.2, 0.3, 0.0, 0.5])
        assert hist.bin_errors[1] == pytest.approx([0.1, 0.2, 0.3, 0.0, 0.5])

    def test_the_raw_data_is_untouched(self):
        hist = self._twice_masked()
        assert hist.bin_content_raw == pytest.approx([1, 2, 3, 4, 5])
        assert hist.bin_errors_raw[0] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
        assert hist.bin_errors_raw[1] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])

    def test_a_second_predicate_sees_the_data_before_any_mask(self):
        """A f(x, y) predicate reads the raw content, so a bin zeroed by the
        first mask is selected on its original value, not on zero."""
        hist = self._twice_masked()
        hist.mask(lambda x, y: y > 3.5)
        assert hist.bin_mask.tolist() == [False, False, False, True, True]
        assert hist.bin_content == pytest.approx([1, 2, 3, 0, 0])

    def test_unmask_after_two_masks_restores_everything(self):
        hist = self._twice_masked()
        hist.unmask()
        assert not hist.is_masked()
        assert hist.bin_mask is None
        assert hist.bin_content == pytest.approx([1, 2, 3, 4, 5])
        assert hist.bin_errors[0] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
        assert hist.bin_errors[1] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])


class TestRegions:
    """The masked and unmasked regions are the bin edges bounding each run
    of masked or unmasked bins."""

    def test_without_a_mask(self):
        hist = _hist([1, 2, 3, 4])
        lows, highs = hist.get_masked_regions()
        assert lows.size == 0 and highs.size == 0
        lows, highs = hist.get_nonmasked_regions()
        assert lows.tolist() == [0.0] and highs.tolist() == [4.0]

    def test_with_two_masked_runs(self):
        hist = _hist([1, 2, 3, 4, 5, 6])
        hist.mask([True, False, True, True, False, False])
        lows, highs = hist.get_masked_regions()
        assert lows.tolist() == [0.0, 2.0] and highs.tolist() == [1.0, 4.0]
        lows, highs = hist.get_nonmasked_regions()
        assert lows.tolist() == [1.0, 4.0] and highs.tolist() == [2.0, 6.0]


class TestStackedMask:
    """A stacked histogram masks its members the way it is masked: the same
    bins zeroed in the stacked content and in every member, one mask shared
    by all, and unmasking restores all of them."""

    @staticmethod
    def _stack():
        return StackedHistogram({'a': _hist([4, 6, 8, 6, 4], errors=[1, 1, 1, 1, 1]),
                                 'b': _hist([2, 3, 4, 3, 2], errors=[1, 1, 1, 1, 1])})

    def test_a_range_masks_the_stack_and_its_members_alike(self):
        stack = self._stack()
        stack.mask((1.5, 3.5))
        assert stack.is_masked()
        assert stack.bin_mask.tolist() == [False, False, True, False, False]
        assert stack.bin_content == pytest.approx([6, 9, 0, 9, 6])
        assert stack.bin_errors[0][2] == 0.0
        assert stack.bin_content_raw == pytest.approx([6, 9, 12, 9, 6])
        for member, content in (('a', [4, 6, 0, 6, 4]), ('b', [2, 3, 0, 3, 2])):
            histogram = stack.histograms[member]
            assert histogram.is_masked()
            assert histogram.bin_mask.tolist() == stack.bin_mask.tolist()
            assert histogram.bin_content == pytest.approx(content)
            assert histogram.bin_errors[0][2] == 0.0

    def test_a_predicate_sees_the_stacked_content(self):
        """A f(x, y) predicate reads the stacked total, and the mask it gives
        applies to every member, whose own content would not select it."""
        stack = self._stack()
        stack.mask(lambda x, y: y > 10)
        assert stack.bin_mask.tolist() == [False, False, True, False, False]
        assert stack.histograms['b'].bin_mask.tolist() == stack.bin_mask.tolist()
        assert stack.histograms['b'].bin_content == pytest.approx([2, 3, 0, 3, 2])

    def test_unmask_restores_the_stack_and_its_members(self):
        stack = self._stack()
        stack.mask((1.5, 3.5))
        stack.unmask()
        assert not stack.is_masked()
        assert stack.bin_mask is None
        assert stack.bin_content == pytest.approx([6, 9, 12, 9, 6])
        assert stack.bin_errors[0][2] == pytest.approx(np.sqrt(2.0))
        for histogram in stack.histograms.values():
            assert not histogram.is_masked()
            assert histogram.bin_mask is None
        assert stack.histograms['a'].bin_content == pytest.approx([4, 6, 8, 6, 4])

    def test_a_second_mask_replaces_the_first_on_the_stack_and_its_members(self):
        stack = self._stack()
        stack.mask((0.5, 2.5))
        stack.mask((2.5, 4.5))
        assert stack.bin_mask.tolist() == [False, False, False, True, False]
        assert stack.bin_content == pytest.approx([6, 9, 12, 0, 6])
        assert stack.bin_content_raw == pytest.approx([6, 9, 12, 9, 6])
        assert stack.bin_errors[0] == pytest.approx([np.sqrt(2.0)] * 3 + [0.0, np.sqrt(2.0)])
        members = (('a', [4, 6, 8, 0, 4], [4, 6, 8, 6, 4]),
                   ('b', [2, 3, 4, 0, 2], [2, 3, 4, 3, 2]))
        for member, content, raw in members:
            histogram = stack.histograms[member]
            assert histogram.bin_mask.tolist() == stack.bin_mask.tolist()
            assert histogram.bin_content == pytest.approx(content)
            assert histogram.bin_content_raw == pytest.approx(raw)
            assert histogram.bin_errors[0] == pytest.approx([1, 1, 1, 0, 1])
        stack.unmask()
        assert not stack.is_masked()
        assert stack.bin_content == pytest.approx([6, 9, 12, 9, 6])
        assert stack.bin_errors[0] == pytest.approx([np.sqrt(2.0)] * 5)
        assert stack.histograms['a'].bin_content == pytest.approx([4, 6, 8, 6, 4])
        assert stack.histograms['a'].bin_errors[0] == pytest.approx([1, 1, 1, 1, 1])

    def test_the_mask_survives_a_copy_and_the_offset_histograms(self):
        """A copy carries the mask of the stack and of its members, and the
        offset histograms the stack draws from carry it too."""
        stack = self._stack()
        stack.mask((1.5, 3.5))
        copied = stack.copy()
        assert copied.bin_mask.tolist() == stack.bin_mask.tolist()
        assert copied.histograms['a'].bin_mask.tolist() == stack.bin_mask.tolist()
        offsets = dict(stack.offset_histograms())
        assert offsets['b'].bin_mask.tolist() == stack.bin_mask.tolist()
        assert offsets['b'].bin_content == pytest.approx([6, 9, 0, 9, 6])


class TestStackedRemoveErrors:

    def test_the_stack_and_its_members_lose_their_errors(self):
        stack = StackedHistogram({'a': _hist([4, 6], errors=[1, 1]),
                                  'b': _hist([2, 3], errors=[1, 1])})
        stack.remove_errors()
        assert stack.bin_errors is None
        assert all(histogram.bin_errors is None for histogram in stack.histograms.values())
        assert stack.bin_content == pytest.approx([6, 9])


class TestErrorInput:

    def test_negative_errors_are_refused_and_nan_content_is_kept(self):
        with pytest.raises(ValueError, match='non-negative'):
            _hist([1, 2, 3], errors=[-1, 1, 1])
        hist = _hist([1, np.nan, 3], errors=[1, np.nan, 1])
        assert np.isnan(hist.bin_content[1]) and np.isnan(hist.bin_errors[0][1])
