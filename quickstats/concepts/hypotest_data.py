"""
Container for the result of a hypothesis test.

The :class:`HypoTestData` class holds the toy test-statistic distributions
and the derived p-values of one hypothesis test in a single object, so a
consumer works with named quantities instead of nested dictionaries.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from quickstats import cached_import

__all__ = ['HypoTestPValues', 'HypoTestData']

_PVALUE_FIELDS = ('CLsplusb', 'CLsplusbError', 'CLb', 'CLbError',
                  'CLs', 'CLsError')


@dataclass(slots=True)
class HypoTestPValues:
    """The p-values of a hypothesis test at one reference point: the
    observed test statistic, or an expected quantile."""

    CLsplusb: float
    CLsplusbError: float
    CLb: float
    CLbError: float
    CLs: float
    CLsError: float

    @property
    def pmu(self) -> float:
        """The signal-plus-background p-value (CLs+b)."""
        return self.CLsplusb

    @property
    def pmu_error(self) -> float:
        """Uncertainty of :attr:`pmu`."""
        return self.CLsplusbError

    @property
    def pb(self) -> float:
        """The background-only p-value (1 - CLb)."""
        return 1.0 - self.CLb

    @property
    def pb_error(self) -> float:
        """Uncertainty of :attr:`pb`."""
        return self.CLbError

    @classmethod
    def from_dict(cls, data: dict) -> HypoTestPValues:
        """Read the p-values from a dict holding the ``CLsplusb``, ``CLb``
        and ``CLs`` values and their ``...Error`` entries; other keys are
        ignored."""
        missing = [key for key in _PVALUE_FIELDS if key not in data]
        if missing:
            raise ValueError(
                f'missing p-value entr{"y" if len(missing) == 1 else "ies"}: '
                f'{", ".join(map(repr, missing))}'
            )
        return cls(**{key: float(data[key]) for key in _PVALUE_FIELDS})

    def to_dict(self) -> dict:
        """The p-values as a plain dict."""
        return {key: getattr(self, key) for key in _PVALUE_FIELDS}


@dataclass(eq=False, slots=True)
class HypoTestData:
    """
    The result of one hypothesis test.

    Holds the null and alternative test-statistic distributions with their
    weights, the observed test statistic and p-values, and the expected
    (median and sigma-band) ones. Build one from a
    ``ROOT.RooStats.HypoTestResult`` with :meth:`from_result`, from the
    dictionary form with :meth:`from_dict`, or directly from arrays.
    """

    null_teststats: NDArray
    null_weights: NDArray
    alt_teststats: NDArray
    alt_weights: NDArray
    observed_teststat: float
    observed_pvalues: HypoTestPValues
    expected_teststats: dict[int, float]
    expected_pvalues: HypoTestPValues

    def __post_init__(self) -> None:
        for name in ('null', 'alt'):
            values = np.asarray(getattr(self, f'{name}_teststats'), dtype=float)
            weights = np.asarray(getattr(self, f'{name}_weights'), dtype=float)
            if values.ndim != 1 or values.shape != weights.shape:
                raise ValueError(
                    f'{name} test statistics and weights must be '
                    f'one-dimensional arrays of the same size, got shapes '
                    f'{values.shape} and {weights.shape}'
                )
            setattr(self, f'{name}_teststats', values)
            setattr(self, f'{name}_weights', weights)
        self.observed_teststat = float(self.observed_teststat)
        self.expected_teststats = {
            int(nsigma): float(value)
            for nsigma, value in dict(self.expected_teststats).items()
        }
        if 0 not in self.expected_teststats:
            raise ValueError(
                'expected_teststats must hold the median expected test '
                'statistic under the key 0'
            )
        for name in ('observed_pvalues', 'expected_pvalues'):
            value = getattr(self, name)
            if isinstance(value, dict):
                setattr(self, name, HypoTestPValues.from_dict(value))
            elif not isinstance(value, HypoTestPValues):
                raise TypeError(
                    f'{name} must be a HypoTestPValues or a dict, '
                    f'got {type(value).__name__}'
                )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HypoTestData):
            return NotImplemented
        return (
            np.array_equal(self.null_teststats, other.null_teststats)
            and np.array_equal(self.null_weights, other.null_weights)
            and np.array_equal(self.alt_teststats, other.alt_teststats)
            and np.array_equal(self.alt_weights, other.alt_weights)
            and self.observed_teststat == other.observed_teststat
            and self.observed_pvalues == other.observed_pvalues
            and self.expected_teststats == other.expected_teststats
            and self.expected_pvalues == other.expected_pvalues
        )

    @property
    def null_size(self) -> int:
        """Number of null-hypothesis toys."""
        return len(self.null_teststats)

    @property
    def alt_size(self) -> int:
        """Number of alternative-hypothesis toys."""
        return len(self.alt_teststats)

    @property
    def max_teststat(self) -> float:
        """The largest test statistic of either distribution."""
        return float(max(self.null_teststats.max(), self.alt_teststats.max()))

    def distribution(self, name: str) -> tuple[NDArray, NDArray]:
        """The ``'null'`` or ``'alt'`` distribution as
        ``(test statistics, weights)``."""
        if name not in ('null', 'alt'):
            raise ValueError(
                f"distribution name must be 'null' or 'alt', got {name!r}"
            )
        return (getattr(self, f'{name}_teststats'),
                getattr(self, f'{name}_weights'))

    def expected_teststat(self, nsigma: int = 0) -> float:
        """The expected test statistic at `nsigma` (0 = the median)."""
        try:
            return self.expected_teststats[nsigma]
        except KeyError:
            available = ', '.join(map(str, sorted(self.expected_teststats)))
            raise KeyError(
                f'no expected test statistic at {nsigma} sigma; '
                f'available: {available}'
            ) from None

    @classmethod
    def from_result(cls, result: "ROOT.RooStats.HypoTestResult") -> HypoTestData:
        """Read a ``ROOT.RooStats.HypoTestResult``."""
        from quickstats.utils.roostats_utils import get_array_quantiles
        ROOT = cached_import('ROOT')
        null_dist = result.GetNullDistribution()
        alt_dist = result.GetAltDistribution()
        null_teststats = np.array(null_dist.GetSamplingDistribution().data())
        null_weights = np.array(null_dist.GetSampleWeights().data())
        alt_teststats = np.array(alt_dist.GetSamplingDistribution().data())
        alt_weights = np.array(alt_dist.GetSampleWeights().data())
        observed_pvalues = HypoTestPValues(
            CLsplusb=result.CLsplusb(), CLsplusbError=result.CLsplusbError(),
            CLb=result.CLb(), CLbError=result.CLbError(),
            CLs=result.CLs(), CLsError=result.CLsError(),
        )
        expected_teststats = get_array_quantiles(alt_teststats)
        median = expected_teststats[0]
        error = ctypes.c_double()
        infinity = ROOT.RooNumber.infinity()
        clsplusb = null_dist.IntegralAndError(
            error, median, infinity, True, True, True)
        clsplusb_error = error.value
        clb = alt_dist.IntegralAndError(
            error, median, infinity, True, True, True)
        clb_error = error.value
        if clb == 0.:
            cls_value, cls_error = -1., -1.
        else:
            cls_value = clsplusb / clb
            cls_error = np.sqrt(
                clsplusb_error ** 2 + clb_error ** 2 * cls_value ** 2
            ) / clb
        expected_pvalues = HypoTestPValues(
            CLsplusb=clsplusb, CLsplusbError=clsplusb_error,
            CLb=clb, CLbError=clb_error,
            CLs=cls_value, CLsError=cls_error,
        )
        return cls(
            null_teststats=null_teststats, null_weights=null_weights,
            alt_teststats=alt_teststats, alt_weights=alt_weights,
            observed_teststat=result.GetTestStatisticData(),
            observed_pvalues=observed_pvalues,
            expected_teststats=expected_teststats,
            expected_pvalues=expected_pvalues,
        )

    @classmethod
    def from_dict(cls, data: dict) -> HypoTestData:
        """
        Read the dictionary form: ``'null'`` and ``'alt'`` entries holding
        ``'data'`` and ``'weight'`` arrays, and ``'observed'`` and
        ``'expected'`` entries holding a ``'teststat'`` (a value, or a
        mapping of sigma to value for the expected one) with the p-values.
        """
        missing = [key for key in ('null', 'alt', 'observed', 'expected')
                   if key not in data]
        if missing:
            raise ValueError(
                'hypothesis-test data is missing the '
                f'{", ".join(map(repr, missing))} '
                f'entr{"y" if len(missing) == 1 else "ies"}'
            )
        return cls(
            null_teststats=data['null']['data'],
            null_weights=data['null']['weight'],
            alt_teststats=data['alt']['data'],
            alt_weights=data['alt']['weight'],
            observed_teststat=data['observed']['teststat'],
            observed_pvalues=HypoTestPValues.from_dict(data['observed']),
            expected_teststats=data['expected']['teststat'],
            expected_pvalues=HypoTestPValues.from_dict(data['expected']),
        )

    def to_dict(self) -> dict:
        """The dictionary form (see :meth:`from_dict`)."""
        return {
            'null': {'data': self.null_teststats,
                     'weight': self.null_weights,
                     'size': self.null_size},
            'alt': {'data': self.alt_teststats,
                    'weight': self.alt_weights,
                    'size': self.alt_size},
            'observed': {'teststat': self.observed_teststat,
                         **self.observed_pvalues.to_dict()},
            'expected': {'teststat': dict(self.expected_teststats),
                         **self.expected_pvalues.to_dict()},
        }
