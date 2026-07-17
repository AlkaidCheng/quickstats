"""
The column layout of the limit table quickstats produces.

``AsymptoticCLs.evaluate_limits`` records the median limit under the key ``0``,
the band edges under ``-2``, ``-1``, ``1`` and ``2``, and the observed limit
under ``'obs'``. The integer keys become strings when the table is written as
JSON, which is why a limit table is read with columns named ``'0'`` and
``'-1'``.

Every plot class reading such a table maps its own standard keys onto those
columns, so the mapping is declared once here. A class whose input renames a
column overrides only that entry, through its ``COLUMN_MAP`` or the
``column_map`` option; the rest of the mapping still resolves.
"""
from typing import Union

__all__ = ["DEFAULT_LIMIT_COLUMN_MAP"]

#: Standard key to the column, or pair of columns, holding it. A pair is a
#: band, given as (lower, upper); a single name is a point.
DEFAULT_LIMIT_COLUMN_MAP: dict[str, Union[str, tuple[str, str]]] = {
    'observed': 'obs',
    'expected': '0',
    '1sigma': ('-1', '1'),
    '2sigma': ('-2', '2'),
}
