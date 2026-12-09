"""
Container for the scan of a hypothesis test inversion.

The :class:`HypoTestInverterData` class holds the CLs scan of a hypothesis
test inversion — the observed p-values with their errors at every scanned
parameter value, and the expected CLs quantiles where the scan carries
toy distributions — so a consumer works with named arrays instead of the
RooStats scan interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from quickstats import cached_import
from quickstats.core.typing import ArrayLike

__all__ = ['HypoTestInverterData']


@dataclass(eq=False, slots=True)
class HypoTestInverterData:
    """
    The CLs scan of one hypothesis test inversion.

    Holds one row per scanned parameter value: the observed CLs, CLb and
    CLs+b with their errors, and — for the scan points whose result stores
    an expected p-value distribution — the expected CLs quantiles at the
    -2 to +2 sigma levels. Rows are sorted by the scanned value.

    Attributes
    ----------
    poi_values : numpy.ndarray of float
        The scanned parameter values, ascending and distinct.
    CLs, CLb, CLsplusb : numpy.ndarray of float
        The observed p-values at each scanned value.
    CLs_errors, CLb_errors, CLsplusb_errors : numpy.ndarray of float
        The uncertainties of the observed CLs, CLb and CLs+b at each
        scanned value.
    two_sided : bool
        Whether the inversion ran a two-sided hypothesis test.
    expected_poi_values : numpy.ndarray of float
        The scanned values whose result stores an expected p-value
        distribution; empty when the result was computed without stored
        toys.
    expected_CLs_quantiles : dict of int to numpy.ndarray of float
        The expected CLs at each sigma level (-2, -1, 0, 1, 2), aligned
        with `expected_poi_values`.
    """

    poi_values: ArrayLike
    CLs: ArrayLike
    CLb: ArrayLike
    CLsplusb: ArrayLike
    CLs_errors: ArrayLike
    CLb_errors: ArrayLike
    CLsplusb_errors: ArrayLike
    two_sided: bool = False
    expected_poi_values: ArrayLike = field(default_factory=lambda: np.array([]))
    expected_CLs_quantiles: dict[int, ArrayLike] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.poi_values = np.asarray(self.poi_values, dtype=float)
        observed = ('CLs', 'CLb', 'CLsplusb',
                    'CLs_errors', 'CLb_errors', 'CLsplusb_errors')
        for name in observed:
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != self.poi_values.shape:
                raise ValueError(
                    f'`{name}` must align with `poi_values`: got shape '
                    f'{values.shape} against {self.poi_values.shape}.'
                )
            setattr(self, name, values)
        self.expected_poi_values = np.asarray(self.expected_poi_values,
                                              dtype=float)
        quantiles = {}
        for level, values in self.expected_CLs_quantiles.items():
            values = np.asarray(values, dtype=float)
            if values.shape != self.expected_poi_values.shape:
                raise ValueError(
                    f'`expected_CLs_quantiles[{level}]` must align with '
                    f'`expected_poi_values`: got shape {values.shape} '
                    f'against {self.expected_poi_values.shape}.'
                )
            quantiles[int(level)] = values
        self.expected_CLs_quantiles = quantiles

        for name in ('poi_values', 'expected_poi_values'):
            unique, counts = np.unique(getattr(self, name),
                                       return_counts=True)
            repeated = unique[counts > 1]
            if len(repeated):
                raise ValueError(
                    f'`{name}` must hold one row per scanned value: '
                    f'repeated {", ".join(map(str, repeated))}.'
                )

        order = np.argsort(self.poi_values)
        for name in ('poi_values', *observed):
            setattr(self, name, getattr(self, name)[order])
        if len(self.expected_poi_values):
            order = np.argsort(self.expected_poi_values)
            self.expected_poi_values = self.expected_poi_values[order]
            self.expected_CLs_quantiles = {
                level: values[order]
                for level, values in self.expected_CLs_quantiles.items()
            }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HypoTestInverterData):
            return NotImplemented
        if self.two_sided != other.two_sided:
            return False
        arrays = ('poi_values', 'CLs', 'CLb', 'CLsplusb',
                  'CLs_errors', 'CLb_errors', 'CLsplusb_errors',
                  'expected_poi_values')
        if not all(np.array_equal(getattr(self, name), getattr(other, name))
                   for name in arrays):
            return False
        if self.expected_CLs_quantiles.keys() != other.expected_CLs_quantiles.keys():
            return False
        return all(
            np.array_equal(values, other.expected_CLs_quantiles[level])
            for level, values in self.expected_CLs_quantiles.items()
        )

    @property
    def size(self) -> int:
        """Number of scanned parameter values."""
        return len(self.poi_values)

    @property
    def has_expected(self) -> bool:
        """Whether any scan point carries an expected p-value
        distribution."""
        return len(self.expected_poi_values) > 0

    def observed_pvalues_by_poi(self) -> dict[float, dict[str, float]]:
        """The observed p-values, one entry per scanned value.

        Returns
        -------
        dict of float to dict of str to float
            For each scanned value, the observed ``'CLs'``, ``'CLb'``
            and ``'CLsplusb'`` with their ``'CLs_error'``,
            ``'CLb_error'`` and ``'CLsplusb_error'``.
        """
        return {
            float(mu): {
                'CLs': self.CLs[index],
                'CLb': self.CLb[index],
                'CLsplusb': self.CLsplusb[index],
                'CLs_error': self.CLs_errors[index],
                'CLb_error': self.CLb_errors[index],
                'CLsplusb_error': self.CLsplusb_errors[index],
            }
            for index, mu in enumerate(self.poi_values)
        }

    def expected_CLs_by_poi(self) -> dict[float, dict[int, float]]:
        """The expected CLs quantiles, one entry per scanned value that
        carries them.

        Returns
        -------
        dict of float to dict of int to float
            For each scanned value with an expected p-value
            distribution, the expected CLs at the -2 to +2 sigma
            levels; empty when the scan stores no toys.
        """
        return {
            float(mu): {level: values[index]
                        for level, values in
                        self.expected_CLs_quantiles.items()}
            for index, mu in enumerate(self.expected_poi_values)
        }

    @classmethod
    def from_result(
        cls,
        result: "ROOT.RooStats.HypoTestInverterResult",  # noqa: F821
    ) -> HypoTestInverterData:
        """Read a ``ROOT.RooStats.HypoTestInverterResult`` into a
        container.

        The observed p-values and their errors are read at every scan
        point. The expected CLs quantiles are reduced from each point's
        expected p-value sampling distribution; a point storing none (a
        result computed without stored toys) contributes no expected
        row. A re-scanned parameter value holds a single entry in the
        result, its toys appended to the point already there, so the
        values read here are distinct.

        Raises
        ------
        TypeError
            If `result` is not a ``ROOT.RooStats.HypoTestInverterResult``.
        """
        from quickstats.utils.roostats_utils import get_array_quantiles
        ROOT = cached_import('ROOT')
        if not isinstance(result, ROOT.RooStats.HypoTestInverterResult):
            raise TypeError(
                'expected a ROOT.RooStats.HypoTestInverterResult, got '
                f'{type(result).__name__}.'
            )
        n_entries = result.ArraySize()
        poi_values, observed = [], {
            'CLs': [], 'CLb': [], 'CLsplusb': [],
            'CLs_errors': [], 'CLb_errors': [], 'CLsplusb_errors': [],
        }
        expected_poi_values = []
        expected_quantiles: dict[int, list[float]] = {}
        for i in range(n_entries):
            poi_values.append(result.GetXValue(i))
            observed['CLs'].append(result.CLs(i))
            observed['CLb'].append(result.CLb(i))
            observed['CLsplusb'].append(result.CLsplusb(i))
            observed['CLs_errors'].append(result.CLsError(i))
            observed['CLb_errors'].append(result.CLbError(i))
            observed['CLsplusb_errors'].append(result.CLsplusbError(i))
            dist = result.GetExpectedPValueDist(i)
            if not dist:
                continue
            values = np.asarray(dist.GetSamplingDistribution().data())
            if not len(values):
                continue
            quantiles = get_array_quantiles(values)
            if not all(np.isfinite(value) for value in quantiles.values()):
                # a point without stored toys can come back with a
                # synthesized distribution whose quantiles are NaN: no
                # usable expected information
                continue
            expected_poi_values.append(result.GetXValue(i))
            for level, value in quantiles.items():
                expected_quantiles.setdefault(level, []).append(value)
        return cls(poi_values=poi_values,
                   two_sided=bool(result.IsTwoSided()),
                   expected_poi_values=expected_poi_values,
                   expected_CLs_quantiles=expected_quantiles,
                   **observed)
