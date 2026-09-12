"""Unit tests for quickstats.concepts.Graph1D: the normalisation of the
points and their errors, masking, selection and interpolation."""
import numpy as np
import pytest

from quickstats.concepts import Graph1D
from quickstats.concepts.graph1d import regularize_errors, select_errors


class TestConstruction:
    """The points come out sorted by x, copied, with the errors as a
    (low, high) pair whatever form they were given in."""

    def test_sorted_input_is_kept_and_copied(self):
        x = np.array([1.0, 2.0, 3.0])
        y = np.array([10.0, 20.0, 30.0])
        graph = Graph1D(x, y, yerr=[1, 2, 3])
        x[0] = 100.0
        y[0] = 100.0
        assert graph.x == pytest.approx([1, 2, 3]) and graph.y == pytest.approx([10, 20, 30])

    def test_the_points_are_sorted_by_x_and_copied(self):
        x = np.array([3.0, 1.0, 2.0])
        graph = Graph1D(x, [30, 10, 20], xerr=[0.3, 0.1, 0.2], yerr=([3, 1, 2], [6, 2, 4]))
        x[0] = 100.0
        assert graph.x == pytest.approx([1, 2, 3]) and graph.y == pytest.approx([10, 20, 30])
        assert graph.xerr[0] == pytest.approx([0.1, 0.2, 0.3])
        assert graph.yerr[0] == pytest.approx([1, 2, 3]) and graph.yerr[1] == pytest.approx([2, 4, 6])
        assert graph.size == len(graph) == 3

    @pytest.mark.parametrize('errors, low, high', [
        pytest.param(None, None, None, id='none'),
        pytest.param(0.5, [0.5, 0.5], [0.5, 0.5], id='scalar'),
        pytest.param([0.1, 0.2], [0.1, 0.2], [0.1, 0.2], id='symmetric'),
        pytest.param(([0.1, 0.2], [0.3, 0.4]), [0.1, 0.2], [0.3, 0.4], id='pair'),
        pytest.param([[0.1, 0.2], [0.3, 0.4]], [0.1, 0.2], [0.3, 0.4], id='2xn'),
    ])
    def test_the_error_forms(self, errors, low, high):
        graph = Graph1D([0, 1], [0, 1], yerr=errors)
        if low is None:
            assert graph.yerr is None and not graph.has_yerr
        else:
            assert graph.has_yerr
            assert graph.yerr[0] == pytest.approx(low) and graph.yerr[1] == pytest.approx(high)

    def test_the_properties_return_copies(self):
        graph = Graph1D([0, 1], [0, 1], yerr=0.5)
        graph.x[0] = 5.0
        graph.y[0] = 5.0
        graph.yerr[0][0] = 5.0
        assert graph.x[0] == 0 and graph.y[0] == 0 and graph.yerr[0][0] == 0.5

    @pytest.mark.parametrize('kwargs, message', [
        pytest.param({'x': [[0, 1]], 'y': [[0, 1]]}, 'one-dimensional', id='2d'),
        pytest.param({'x': [0, 1, 2], 'y': [0, 1]}, 'shape of x', id='shape'),
        pytest.param({'x': [0, np.nan], 'y': [0, 1]}, 'finite', id='nan-x'),
        pytest.param({'x': [0, 1, 1], 'y': [0, 1, 2]}, 'duplicates', id='duplicates'),
        pytest.param({'x': [0, 1], 'y': [0, 1], 'yerr': [-1, 1]}, 'non-negative', id='negative-error'),
        pytest.param({'x': [0, 1], 'y': [0, 1], 'yerr': [np.inf, 1]}, 'finite', id='infinite-error'),
        pytest.param({'x': [0, 1], 'y': [0, 1], 'yerr': ([1], [1], [1])}, 'pair', id='triple'),
        pytest.param({'x': [0, 1], 'y': [0, 1], 'yerr': [[1, 2], [3]]}, 'must be a number, an array', id='ragged'),
        pytest.param({'x': [0, 1], 'y': [0, 1], 'xerr': [1, 1, 1]}, 'one entry per point', id='error-size'),
    ])
    def test_invalid_input_is_refused(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            Graph1D(**kwargs)

    def test_repr(self):
        graph = Graph1D([0, 1, 2], [0, 1, 2], yerr=1)
        assert repr(graph) == 'Graph1D(size=3, xerr=False, yerr=True)'
        graph.mask([0.5, 2.5])
        assert repr(graph) == 'Graph1D(size=3, xerr=False, yerr=True, masked=2)'


class TestBounds:

    def test_bounds_add_and_subtract_the_errors(self):
        graph = Graph1D([0, 1], [10, 20], xerr=0.5, yerr=([1, 2], [3, 4]))
        assert graph.x_bounds[0] == pytest.approx([-0.5, 0.5]) and graph.x_bounds[1] == pytest.approx([0.5, 1.5])
        assert graph.y_bounds[0] == pytest.approx([9, 18]) and graph.y_bounds[1] == pytest.approx([13, 24])

    def test_bounds_collapse_without_errors(self):
        graph = Graph1D([0, 1], [10, 20])
        assert graph.x_bounds[0] == pytest.approx([0, 1]) and graph.x_bounds[1] == pytest.approx([0, 1])
        assert graph.y_bounds[0] == pytest.approx([10, 20]) and graph.y_bounds[1] == pytest.approx([10, 20])


class TestMask:
    """A mask blinds points: their values and errors read as the fill while
    the raw data stay; the mask is a range, a predicate or the flags."""

    @pytest.fixture
    def graph(self):
        return Graph1D(np.arange(5.0), [0, 1, 4, 9, 16], yerr=1.0)

    def test_no_mask(self, graph):
        assert not graph.is_masked()
        assert not graph.masked.any() and graph.visible.all()
        assert graph.runs() == [slice(0, 5)] and graph.runs(masked=True) == []

    def test_a_range_masks_its_open_interval(self, graph):
        graph.mask([1, 3])
        assert graph.is_masked()
        np.testing.assert_array_equal(graph.masked, [False, False, True, False, False])
        assert graph.y == pytest.approx([0, 1, np.nan, 9, 16], nan_ok=True)
        assert graph.y_raw == pytest.approx([0, 1, 4, 9, 16])
        assert np.isnan(graph.yerr[0][2]) and graph.yerr_raw[0][2] == 1.0
        assert np.isnan(graph.y_bounds[1][2])

    def test_a_predicate_and_flags(self, graph):
        graph.mask(lambda x, y: y > 5)
        np.testing.assert_array_equal(graph.masked, [False, False, False, True, True])
        graph.mask([True, False, False, False, True])
        np.testing.assert_array_equal(graph.masked, [True, False, False, False, True])
        with pytest.raises(ValueError, match='shape of x'):
            graph.mask([True, False])

    def test_a_new_mask_replaces_the_old_and_unmask_removes_it(self, graph):
        graph.mask([1, 3])
        graph.mask([2, 4])
        np.testing.assert_array_equal(graph.masked, [False, False, False, True, False])
        graph.unmask()
        assert not graph.is_masked() and graph.y == pytest.approx(graph.y_raw)

    def test_fully_masked_means_every_point(self, graph):
        assert not graph.fully_masked
        graph.mask([1, 3])
        assert not graph.fully_masked
        graph.mask([-1, 5])
        assert graph.fully_masked

    def test_an_empty_mask_still_applies(self, graph):
        graph.mask([100, 200])
        assert graph.is_masked() and not graph.masked.any()

    def test_runs(self, graph):
        graph.mask([True, False, False, True, False])
        assert graph.runs() == [slice(1, 3), slice(4, 5)]
        assert graph.runs(masked=True) == [slice(0, 1), slice(3, 4)]

    def test_the_fill_has_a_class_default_and_an_instance_value(self, graph):
        class ZeroFilled(Graph1D):
            MASKED_FILL = 0.0

        zero = ZeroFilled(graph.x, graph.y, yerr=1.0)
        zero.mask([1, 3])
        assert zero.y == pytest.approx([0, 1, 0, 9, 16]) and zero.yerr[0][2] == 0.0
        chosen = Graph1D(graph.x, graph.y, yerr=1.0, masked_fill=-1)
        chosen.mask([1, 3])
        assert chosen.y[2] == -1 and chosen.y_bounds[0][2] == -1
        chosen.masked_fill = 99.0
        assert chosen.y[2] == 99.0 and chosen.select(slice(1, 3)).masked_fill == 99.0


class TestSelection:

    def test_take_reads_the_points_masked_or_raw(self):
        graph = Graph1D(np.arange(4.0), [0, 1, 4, 9], xerr=0.5, yerr=([1, 2, 3, 4], [1, 1, 1, 1]))
        graph.mask([0.5, 1.5])
        x, y, xerr, yerr = graph.take(slice(0, 3))
        assert x == pytest.approx([0, 1, 2]) and y == pytest.approx([0, np.nan, 4], nan_ok=True)
        assert xerr[0] == pytest.approx([0.5] * 3) and np.isnan(yerr[0][1]) and yerr[1][2] == 1
        _, y, _, yerr = graph.take([1, 3], raw=True)
        assert y == pytest.approx([1, 9]) and yerr[0] == pytest.approx([2, 4])
        assert graph.take()[1] == pytest.approx(graph.y, nan_ok=True)
        assert Graph1D([0, 1], [0, 1]).take()[2:] == (None, None)

    def test_take_returns_independent_arrays(self):
        graph = Graph1D(np.arange(3.0), [0, 1, 4], yerr=1.0)
        x, y, _, yerr = graph.take(slice(None), raw=True)
        x[0] = y[0] = yerr[0][0] = 100.0
        assert graph.x[0] == 0 and graph.y_raw[0] == 0 and graph.yerr_raw[0][0] == 1

    def test_band_over_a_selection(self):
        graph = Graph1D(np.arange(4.0), [0, 1, 4, 9], yerr=([1, 2, 3, 4], [1, 1, 1, 1]))
        graph.mask([0.5, 1.5])
        low, high = graph.band(slice(1, 3))
        assert np.isnan(low[0]) and np.isnan(high[0])
        assert low[1] == pytest.approx(1) and high[1] == pytest.approx(5)
        low, high = graph.band(slice(1, 3), raw=True)
        assert low == pytest.approx([-1, 1]) and high == pytest.approx([2, 5])
        assert Graph1D([0, 1], [3, 4]).band() == (pytest.approx([3, 4]), pytest.approx([3, 4]))

    def test_select_errors_picks_a_pair(self):
        errors = (np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
        low, high = select_errors(errors, [0, 2])
        assert low == pytest.approx([1, 3]) and high == pytest.approx([4, 6])
        assert select_errors(None, [0]) is None
        picked = select_errors(errors, slice(0, 2))[0]
        picked[0] = 100.0
        assert errors[0][0] == 1.0

    def test_select_keeps_errors_and_mask(self):
        graph = Graph1D(np.arange(4.0), [0, 1, 4, 9], xerr=0.5, yerr=([1, 2, 3, 4], [1, 1, 1, 1]))
        graph.mask([0.5, 2.5])
        part = graph.select(slice(1, 3))
        assert part.x == pytest.approx([1, 2]) and part.y_raw == pytest.approx([1, 4])
        assert part.xerr[0] == pytest.approx([0.5, 0.5]) and part.yerr_raw[0] == pytest.approx([2, 3])
        np.testing.assert_array_equal(part.masked, [True, True])
        flagged = graph[graph.visible]
        assert flagged.x == pytest.approx([0, 3]) and not flagged.masked.any()
        assert isinstance(graph[[0, 3]], Graph1D)

    def test_a_selection_is_independent_of_its_source(self):
        graph = Graph1D(np.arange(4.0), [0, 1, 4, 9], yerr=1.0)
        graph.mask([0.5, 1.5])
        sliced, flagged = graph[1:3], graph[[1, 2]]
        graph._y[1] = 100.0
        graph._masked[1] = False
        assert sliced.y_raw[0] == 1 and flagged.y_raw[0] == 1
        assert sliced.masked[0] and flagged.masked[0]

    def test_a_selection_keeps_the_order(self):
        graph = Graph1D(np.arange(4.0), [0, 1, 4, 9])
        for selection in (slice(None, None, -1), [2, 1], [1, 1]):
            with pytest.raises(ValueError, match='keep the order'):
                graph.select(selection)
        assert graph[::2].x == pytest.approx([0, 2])

    def test_copy_is_independent(self):
        graph = Graph1D([0, 1], [0, 1], yerr=1.0)
        graph.mask([-1, 0.5])
        other = graph.copy()
        other.unmask()
        assert graph.is_masked() and not other.is_masked()
        assert other.y == pytest.approx([0, 1])


class TestInterpolation:
    """Values between the points follow the chosen strategy; outside the
    points every named strategy holds the nearest end point."""

    @pytest.fixture
    def graph(self):
        return Graph1D([0, 1, 2], [0, 10, 40], yerr=([0, 1, 4], [0, 2, 8]))

    def test_linear_is_the_default(self, graph):
        assert graph.interpolate(0.5) == pytest.approx([5])
        assert graph.interpolate([0.5, 1.5, 3]) == pytest.approx([5, 25, 40])

    @pytest.mark.parametrize('method, expected', [
        pytest.param('nearest', [0, 10, 40, 0, 40], id='nearest'),
        pytest.param('previous', [0, 10, 10, 0, 40], id='previous'),
        pytest.param('next', [10, 40, 40, 0, 40], id='next'),
    ])
    def test_the_named_strategies(self, graph, method, expected):
        assert graph.interpolate([0.4, 1.4, 1.6, -1, 5], method) == pytest.approx(expected)

    def test_a_callable_strategy(self, graph):
        constant = graph.interpolate([0.5, 1.5], lambda x_new, x, y: np.full(x_new.shape, y.max()))
        assert constant == pytest.approx([40, 40])

    def test_an_unknown_strategy_is_refused(self, graph):
        with pytest.raises(ValueError, match='InterpolationMethod'):
            graph.interpolate(0.5, 'quintic')

    def test_the_method_takes_the_enum_or_its_name(self, graph):
        from quickstats.maths.interpolation import InterpolationMethod
        assert graph.interpolate(0.5, InterpolationMethod.PREVIOUS) == graph.interpolate(0.5, 'previous')
        assert graph.interpolate(1.0, 'cubic') == pytest.approx([10])

    def test_the_bounds_interpolate_each_side(self, graph):
        low, high = graph.interpolate_bounds(1.5)
        assert low == pytest.approx([(9 + 36) / 2]) and high == pytest.approx([(12 + 48) / 2])

    def test_a_respected_mask_leaves_the_masked_points_out(self, graph):
        # x = 1 masked: the visible points 0 and 2 bridge it
        graph.mask([0.5, 1.5])
        assert graph.interpolate([0.5, 1.0, 1.5]) == pytest.approx([10, 20, 30])
        assert graph.interpolate(1.4, 'nearest') == pytest.approx([40])
        low, high = graph.interpolate_bounds(1.0)
        assert low == pytest.approx([18]) and high == pytest.approx([24])

    def test_an_ignored_mask_reads_the_raw_data(self, graph):
        graph.mask([0.5, 1.5])
        assert graph.interpolate([0.5, 1.0, 1.5], respect_mask=False) == pytest.approx([5, 10, 25])
        assert graph.interpolate(1.4, 'nearest', respect_mask=False) == pytest.approx([10])
        low, high = graph.interpolate_bounds(1.0, respect_mask=False)
        assert low == pytest.approx([9]) and high == pytest.approx([12])

    def test_too_few_visible_points_are_refused(self, graph):
        graph.mask([0.5, 2.5])
        with pytest.raises(ValueError, match='at least two'):
            graph.interpolate(0.5)
        assert graph.interpolate(0.5, respect_mask=False) == pytest.approx([5])


class TestRegularizeErrors:
    """The public error helper behind the constructor: numbers need the
    size, arrays set it, and every refusal says what is wrong."""

    def test_numbers_need_the_size_and_arrays_set_it(self):
        low, high = regularize_errors(0.5, size=3)
        assert low == pytest.approx([0.5] * 3) and high == pytest.approx([0.5] * 3)
        low, high = regularize_errors((1, 2), size=2)
        assert low == pytest.approx([1, 1]) and high == pytest.approx([2, 2])
        low, high = regularize_errors([1, 2, 3])
        assert low == pytest.approx([1, 2, 3]) and high is not low
        assert regularize_errors([1, 2, 3], size=3)[1] == pytest.approx([1, 2, 3])

    def test_the_name_is_optional(self):
        with pytest.raises(ValueError, match='^errors must be non-negative'):
            regularize_errors([-1])
        with pytest.raises(ValueError, match='^yerr must be non-negative'):
            regularize_errors([-1], name='yerr')

    @pytest.mark.parametrize('errors, size, message', [
        pytest.param(0.5, None, 'need the size option', id='number-without-size'),
        pytest.param(([1, 2], [1, 2, 3]), None, 'differ in length, 2 and 3', id='pair-lengths'),
        pytest.param([1, 2, 3], 2, r'one entry per point \(2\), got 3', id='size-mismatch'),
        pytest.param((1, [1, 2]), 2, 'both be numbers or both be arrays', id='mixed-pair'),
        pytest.param(np.ones((3, 2)), None, 'numbers or one-dimensional arrays', id='2d'),
        pytest.param(([1], [1], [1]), None, r'\(low, high\) pair, got 3 entries', id='triple'),
        pytest.param([np.inf, 1], None, 'finite', id='infinite'),
    ])
    def test_the_refusals_say_what_is_wrong(self, errors, size, message):
        with pytest.raises(ValueError, match=message):
            regularize_errors(errors, size=size)
