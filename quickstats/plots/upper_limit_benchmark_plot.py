from typing import Optional, Union
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from quickstats import mappings as mp
from quickstats.core.typing import ARRAY_TYPES
from quickstats.plots.template import create_transform
from quickstats.plots import AbstractPlot
from quickstats.plots.limit_schema import DEFAULT_LIMIT_COLUMN_MAP
from quickstats.utils.common_utils import combine_dict
from quickstats.maths.histograms import HistComparisonMode

class UpperLimitBenchmarkPlot(AbstractPlot):

    STYLES = {
        'figure':{
            'figsize': (11.111, 8.333),
            'dpi': 72,
            'facecolor': "#FFFFFF"
        },
        'ylabel':{
            'labelpad': 0
        },
        'plot': {
            'linestyle': 'none',
            'marker': 'o',
            'markersize': 8
        }
    }

    # Per-object style defaults, resolved through ``get_target_styles`` keyed by
    # the standard key and the drawing artist. Every object is resolved per
    # benchmark under a ``'<dataset>.<benchmark>.<key>'`` domain, so an
    # alternative dataset's defaults, which apply to all of its benchmarks,
    # carry a wildcard benchmark component (``'<dataset>.*.<key>'``) and hold
    # only the differences from the base per-object styling, mirroring how
    # COLOR_MAP / LABEL_MAP scope their alternative-dataset entries.
    STYLES_MAP = {
        '2sigma': {
            'fill_between': {
                'alpha': 1
            }
        },
        '1sigma': {
            'fill_between': {
                'alpha': 1
            }
        },
        'expected': {
            'plot': {
                'markerfacecolor': 'None',
                'marker': 'o'
            }
        },
        'observed': {
            'plot': {
                'marker': 'o'
            }
        },
        'theory': {
            'plot': {
                'marker': 'P'
            }
        },
        'theory_unc': {
            'fill_between': {
                'alpha': 1
            }
        },
        'shade': {
            'fill_between': {
                'hatch': '/',
                'alpha': 0.5,
                'color': 'gray'
            }
        },
        # default overrides for every benchmark of the alternative dataset 'alt'
        'alt.*.expected': {
            'plot': {
                'marker': '^'
            }
        },
        'alt.*.observed': {
            'plot': {
                'marker': '^'
            }
        },
        'alt.*.shade': {
            'fill_between': {
                'hatch': '\\'
            }
        }
    }

    # The standard keys every dataset contributes, in legend order: the
    # topmost object first, which is the order the canvas is painted in
    # reversed. A draw selects any subset of them; this order is what the
    # default legend follows, whatever order they were asked for in.
    DATA_KEYS = ('observed', 'expected', '1sigma', '2sigma')

    # The primary dataset's domain. Like UpperLimit2DPlot, it is scoped only
    # once a second dataset is drawn: the primary registers bare ('<key>',
    # '<benchmark>.<key>') when it is alone -- the simple single-dataset case --
    # and under 'primary' ('primary.<key>', 'primary.<benchmark>.<key>') when an
    # alternative dataset joins it, so the two can be told apart and named in
    # legend_order.
    PRIMARY_DOMAIN = 'primary'

    COLUMN_MAP = DEFAULT_LIMIT_COLUMN_MAP

    COLOR_MAP = {
        '2sigma' : 'hh:darkyellow',
        '1sigma' : 'hh:lightturquoise',
        'expected' : 'k',
        'observed' : 'k',
        'alt.*.2sigma' : '#ffcc00',
        'alt.*.1sigma' : '#00cc00',
        'alt.*.expected': 'r',
        'alt.*.observed': 'r',
        'theory' : 'darkred',
        'theory_unc' : 'hh:darkpink'
    }

    LABEL_MAP = {
        '2sigma': r'Expected limit $\pm 2\sigma$',
        '1sigma': r'Expected limit $\pm 1\sigma$',
        'expected': r'Expected limit (95% CL)',
        'observed': r'Observed limit (95% CL)',
        'alt.*.2sigma': r'Alt. Expected limit $\pm 2\sigma$',
        'alt.*.1sigma': r'Alt. Expected limit $\pm 1\sigma$',
        'alt.*.expected': r'Alt. Expected limit (95% CL)',
        'alt.*.observed': r'Alt. Observed limit (95% CL)',
        'theory'  : r'Theory prediction'
    }

    CONFIG = {
        'xmargin': 0.3,
        'sigma_width': 0.6,
        'hide_shaded_data': True,
        'shade_main_panel': True,
        'shade_comparison_panel': False,
        'polygon_legend_border': True
    }

    @property
    def theory_func(self):
        return self._theory_func

    @property
    def theory_columns(self):
        """The data columns the theory function's parameters are read from."""
        return self._theory_columns

    def __init__(self, data:pd.DataFrame,
                 theory_func:Callable=None,
                 theory_columns:Optional[Iterable[str]]=None,
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict]=None,
                 column_map:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 config:Optional[dict]=None,
                 styles_map:Optional[dict]=None,
                 analysis_label_options:Optional[Union[dict, str]]=None):
        """
        Parameters
        ----------
        data : pandas.DataFrame
            Upper limit data, one row per benchmark point, indexed by the
            benchmark names. The limits are read through
            :attr:`UpperLimitBenchmarkPlot.COLUMN_MAP`, which by default
            expects the expected limit in column '0', the sigma bands in
            columns '-2', '-1', '1', '2', and the observed limit in 'obs' —
            the layout quickstats writes. Any further columns are the
            caller's, and are read only if named in `theory_columns`.
        theory_func : callable, optional
            Theory prediction, called with one array per column named in
            `theory_columns`, used for drawing theory points and scaling
            limits to the prediction.
        theory_columns : iterable of str, optional
            The data columns holding the benchmark parameters, in the order
            `theory_func` takes them — e.g. ``('kl', 'kt')``. Required
            whenever `theory_func` is given. See
            :meth:`set_theory_function`.
        color_map : dict, optional
            Overrides for the standard colors, keyed by '2sigma', '1sigma',
            'expected', 'observed', 'theory' and 'theory_unc'. The keys follow
            a ``'<dataset>.<benchmark>.<key>'`` grammar, broad to narrow, with
            the outer levels dropped when they are not needed. A bare
            ``'expected'`` colors the primary dataset's expected everywhere; a
            single primary benchmark is ``'<benchmark>.expected'``. An
            alternative dataset (registered under `target` in
            :meth:`add_alternative_data`) colors all of its benchmarks with a
            wildcard, ``'<target>.*.expected'`` — e.g. ``{'alt.*.expected': 'b'}``
            — and one of its benchmarks with ``'<target>.<benchmark>.expected'``,
            which, being more specific, overrides the wildcard. A key with no
            entry falls back to the standard color; defaults are provided for
            the default domain 'alt'.
        column_map : dict, optional
            Overrides for the data column each standard key is read from,
            keyed by the standard key. A band is given as a (lower, upper)
            pair of column names, a point as a single name — e.g.
            ``{'observed': 'obs_run2'}``. An entry left out keeps its default.
            See :attr:`UpperLimitBenchmarkPlot.COLUMN_MAP`.
        label_map : dict, optional
            Overrides for the standard legend labels. The standard keys are
            '2sigma', '1sigma', 'expected', 'observed' and 'theory'. The keys
            follow the same ``'<dataset>.<benchmark>.<key>'`` grammar as
            `color_map`: a bare ``'expected'`` labels the primary everywhere,
            ``'<benchmark>.expected'`` a single primary benchmark, an
            alternative dataset all of its benchmarks with a wildcard
            ``'<target>.*.expected'`` — e.g. ``{'alt.*.expected': 'Run 2 expected'}``
            — and one of its benchmarks with ``'<target>.<benchmark>.expected'``.
            A key with no entry falls back to the standard label; defaults are
            provided for the default domain 'alt'.
        styles : dict or str, optional
            Global styles for plot elements.
        config : dict, optional
            Plot configuration overrides. See
            :attr:`UpperLimitBenchmarkPlot.CONFIG`.
        styles_map : dict, optional
            Per-object style overrides, keyed by the standard key
            ('2sigma', '1sigma', 'expected', 'observed', 'theory',
            'theory_unc', 'shade') and then by the drawing artist
            ('fill_between' for a band or 'plot' for a marker). The keys follow
            the same ``'<dataset>.<benchmark>.<key>'`` grammar as `color_map`:
            a bare ``'expected'`` styles the primary everywhere,
            ``'<benchmark>.expected'`` a single primary benchmark, an
            alternative dataset all of its benchmarks with a wildcard
            ``'<target>.*.expected'`` — e.g.
            ``{'alt.*.expected': {'plot': {'marker': 's'}}}`` — and one of its
            benchmarks with ``'<target>.<benchmark>.expected'``. See
            :attr:`UpperLimitBenchmarkPlot.STYLES_MAP`.
        analysis_label_options : dict or str, optional
            Options for analysis-label rendering.
        """
        # merged up the MRO, as COLOR_MAP and LABEL_MAP are, so a subclass
        # renaming one column keeps the rest rather than replacing the map
        self.column_map = mp.merge_classattr(type(self), 'COLUMN_MAP', copy=True)
        self.column_map &= column_map
        super().__init__(color_map=color_map,
                         label_map=label_map,
                         styles=styles, config=config,
                         styles_map=styles_map,
                         analysis_label_options=analysis_label_options)
        self.data = data.copy()
        self.set_theory_function(theory_func, theory_columns)
        self.alt_data = {}
        self.hline_data = []

    def add_alternative_data(self, data:Optional[pd.DataFrame],
                             name:str="alt",
                             color_map:Optional[dict]=None,
                             label_map:Optional[dict]=None,
                             styles_map:Optional[dict]=None):
        """
        Add an alternative limit dataset to overlay on the same axis.

        The dataset is drawn under its own domain — the given ``name`` is its
        ``target`` — so its colors, labels and styles follow the same contract
        as the constructor's ``color_map`` / ``label_map`` / ``styles_map``:
        pass them keyed by the standard key, and because the override applies to
        all of the dataset's benchmarks it is stored under a wildcard benchmark
        (``'<name>.*.<key>'``). Equivalently, that domain-qualified key can be
        supplied to the constructor directly, and a single benchmark of the
        dataset addressed with ``'<name>.<benchmark>.<key>'``. Keys not
        overridden fall back to the dataset class defaults (provided for the
        default domain ``'alt'``) and then to the standard styling.

        Parameters
        ----------
        data : pandas.DataFrame
            Limit data in the same format as the primary data.
        name : str, default "alt"
            Name of the dataset; also the ``target`` domain it registers under
            in the color, label and styles maps. The class ships defaults for
            the default domain ``'alt'``.
        color_map : dict, optional
            Color overrides for this dataset. A bare standard key ('2sigma',
            '1sigma', 'expected', 'observed', ...) colors every benchmark and is
            stored under the wildcard-benchmark domain (``'<name>.*.<key>'``); a
            single benchmark's ``'<benchmark>.<key>'`` colors that one row
            (stored ``'<name>.<benchmark>.<key>'``). A key of more than two
            parts is refused.
        label_map : dict, optional
            Legend-label overrides for this dataset, keyed as `color_map`: a
            bare ``'<key>'`` (all benchmarks, ``'<name>.*.<key>'``) or a single
            benchmark's ``'<benchmark>.<key>'`` (``'<name>.<benchmark>.<key>'``).
        styles_map : dict, optional
            Per-object style overrides for this dataset, keyed as `color_map`
            (a bare ``'<key>'`` or a single benchmark's ``'<benchmark>.<key>'``)
            and then by the drawing artist ('fill_between' for a band or 'plot'
            for a marker) — the same structure as the constructor's ``styles_map``.
        """
        # the dataset qualifies every domain it contributes, so it is split and
        # matched: an atom. A bare-key override applies to all of its benchmarks
        # ('<name>.*.<key>'), a '<benchmark>.<key>' override to one row
        # ('<name>.<benchmark>.<key>') -- the '<dataset>.<benchmark>.<key>'
        # grammar the draw resolves under. The overrides are scoped up front, so
        # a refusal -- of the name or a key -- leaves nothing behind.
        color_entries = {self._dataset_scope(self.color_map, name, key): color
                         for key, color in (color_map or {}).items()}
        label_entries = {self._dataset_scope(self.label_map, name, key): label
                         for key, label in (label_map or {}).items()}
        styles_entries = {self._dataset_scope(self.styles_map, name, key): style
                          for key, style in (styles_map or {}).items()}
        self._register_name(name, 'dataset')
        self.alt_data[name] = data
        for scoped, color in color_entries.items():
            self.color_map[scoped] = color
        for scoped, label in label_entries.items():
            self.label_map[scoped] = label
        if styles_entries:
            self.update_styles_map(styles_entries)

    @staticmethod
    def _dataset_scope(node, name:str, key:str) -> str:
        """
        Scope an :meth:`add_alternative_data` override key under its dataset.

        The caller's ``key`` is either a bare ``'<key>'`` -- which applies to
        every benchmark of the dataset, so it takes a wildcard benchmark
        (``'<name>.*.<key>'``) -- or a single benchmark's ``'<benchmark>.<key>'``,
        already carrying the benchmark, which scopes that one row
        (``'<name>.<benchmark>.<key>'``). A key of more than two parts is
        refused: a dataset override reaches one key of at most one benchmark.
        """
        parts = key.split('.')
        if len(parts) == 1:
            return node.format(name, '*', key)
        if len(parts) == 2:
            return node.format(name, key)
        raise ValueError(
            f"add_alternative_data override key {key!r} has more than two "
            "parts; it is a '<key>' or a single benchmark's '<benchmark>.<key>'"
        )

    @staticmethod
    def _element_domain(key:str, dataset:Optional[str]=None,
                        benchmark:Optional[str]=None) -> str:
        """
        The resolution domain for a drawn object: broad to narrow.

        The object's ``key`` is scoped by its ``dataset`` and, when the object
        is drawn per benchmark, its ``benchmark`` — ``'<dataset>.<benchmark>.<key>'``:
        in the dataset, in the benchmark row, the keyed object. The dataset sits
        outermost, matching every other plot class, so the common single-dataset
        case leaves it off: a primary-dataset row is addressed directly as
        ``'<benchmark>.<key>'``, and a primary default as the bare ``'<key>'``.

        Because every object carries a benchmark component, a default that
        applies to a *whole* alternative dataset uses a wildcard benchmark
        (``'<dataset>.*.<key>'``); an exact ``'<dataset>.<benchmark>.<key>'``
        pins a single row and, being more specific, overrides it. The domain is
        the ``target`` passed to :meth:`get_target_styles` /
        :meth:`get_target_color` / :meth:`get_target_label`, which resolve the
        styling, colour and label together.
        """
        return '.'.join(part for part in (dataset, benchmark, key) if part)

    def _register_benchmarks(self, df:pd.DataFrame) -> None:
        """
        Declare a frame's benchmarks as names.

        A benchmark scopes the handles of the row it names (the middle
        component of '<dataset>.<benchmark>.<key>'), so it is split and matched:
        an atom, and one that may carry neither the scope separator nor the
        wildcard. It comes from the index and is re-derived every draw, so it is
        transient — bound by the draw rather than declared by a caller.
        """
        for benchmark in df.index:
            self._register_name(str(benchmark), 'benchmark', transient=True)

    def _paint_order(self, keys:Iterable[str]) -> list[str]:
        """
        Order the requested keys back to front.

        ``DATA_KEYS`` lists the objects topmost first, which is the order the
        legend reads them in; the canvas is painted in the opposite one, so a
        wider band goes down before the narrower band that sits on it.
        """
        return [key for key in reversed(self.DATA_KEYS) if key in keys]

    def _is_band(self, key:str) -> bool:
        """Whether a key is drawn from a pair of columns rather than one."""
        return isinstance(self.column_map[key], ARRAY_TYPES)

    def _value_columns(self) -> list[str]:
        """Every data column a limit is read from, a band contributing both."""
        columns = []
        for key in self.DATA_KEYS:
            column = self.column_map[key]
            columns.extend(column if self._is_band(key) else [column])
        return columns

    def _resolve_data_keys(self, data_keys:Optional[Iterable[str]]=None) -> frozenset[str]:
        """
        Validate a requested set of data keys.

        Parameters
        ----------
        data_keys : iterable of str, optional
            The standard keys to draw, in any order. A bare string is taken as
            a single key. Defaults to every key in
            :attr:`UpperLimitBenchmarkPlot.DATA_KEYS`.

        Returns
        -------
        frozenset[str]
            The requested keys. Order carries no meaning: what is drawn is a
            set, and the legend follows the order of ``DATA_KEYS``.

        Raises
        ------
        ValueError
            If a key is not one of ``DATA_KEYS``.
        """
        if data_keys is None:
            return frozenset(self.DATA_KEYS)
        if isinstance(data_keys, str):
            data_keys = (data_keys,)
        keys = frozenset(data_keys)
        unknown = keys - frozenset(self.DATA_KEYS)
        if unknown:
            raise ValueError(
                f'unknown data key(s) {sorted(unknown)}; the standard keys are '
                f'{list(self.DATA_KEYS)}'
            )
        return keys

    def _resolve_legend_order(self, target_kwargs:dict, draw_theory:bool,
                              primary_domain:Optional[str]=None) -> list[str]:
        """
        Resolve the default legend order from what a draw actually draws.

        A draw chooses its datasets through ``alt_draw_options`` and its keys
        through the ``draw_*`` options, so the order can only be settled once
        those are known. It names the default '<dataset>.<key>' entry of each
        drawn key of each drawn dataset -- the primary first -- so a dataset
        does not draw unlabelled.

        Parameters
        ----------
        target_kwargs : dict
            The per-dataset draw options, keyed by dataset name (``None`` for
            the primary dataset).
        draw_theory : bool
            Whether this draw draws the theory prediction.
        primary_domain : str, optional
            The primary dataset's domain -- ``None`` (bare) when it is alone,
            ``'primary'`` when an alternative dataset joins it.

        Returns
        -------
        list[str]
            The default legend keys this draw registers, in display order.
        """
        order = []
        for target, kwargs in target_kwargs.items():
            domain = primary_domain if target is None else target
            keys = kwargs['data_keys']
            order.extend(
                key if domain is None else self.legend_data.format(domain, key)
                for key in self.DATA_KEYS if key in keys
            )
        if draw_theory:
            order.append('theory')
        return order

    @staticmethod
    def _validate_legend_order(legend_order:Iterable[str]) -> None:
        """
        Reject a wildcard in a caller's legend order.

        A ``legend_order`` names specific handles verbatim -- a bare key
        ('expected'), a dataset's key ('alt.expected') or a single benchmark's
        ('primary.SM1.expected', 'alt.SM2.1sigma'). A wildcard would name a set
        rather than one handle, so it is refused.
        """
        wild = [name for name in legend_order if isinstance(name, str) and '*' in name]
        if wild:
            raise ValueError(
                f'legend_order names must be specific handles, not wildcards: {wild}'
            )

    def set_theory_function(self, func:Optional[Callable]=None,
                            columns:Optional[Iterable[str]]=None):
        """
        Set the theory prediction and the columns its parameters are read from.

        Parameters
        ----------
        func : callable, optional
            Theory prediction, called with one array per parameter column, in
            the order the columns are given. Passing ``None`` clears it.
        columns : iterable of str, optional
            The data columns holding the benchmark parameters, in the order
            the function takes them — e.g. ``('kl', 'kt')``. A bare string is
            taken as a single column. Required whenever `func` is given: the
            function is called with these and nothing else.

        Raises
        ------
        TypeError
            If `func` is not callable.
        ValueError
            If `func` is given without `columns`.
        """
        if func is None:
            self._theory_func = None
            self._theory_columns = ()
            return
        if not isinstance(func, Callable):
            raise TypeError('theory function must be callable')
        if columns is None:
            raise ValueError(
                'a theory function is called with the benchmark parameters, so the '
                'columns holding them must be named, e.g. '
                "set_theory_function(func, columns=('kl', 'kt'))"
            )
        if isinstance(columns, str):
            columns = (columns,)
        columns = tuple(columns)
        if not columns:
            raise ValueError('at least one theory parameter column must be named')
        self._theory_func = func
        self._theory_columns = columns

    def get_theory_prediction(self, *x:np.ndarray):
        if self.theory_func is None:
            raise RuntimeError('theory function not set')
        prediction = self.theory_func(*x)
        if not isinstance(prediction, tuple):
            return *x, prediction, None, None
        if len(prediction) == (len(x) + 1):
            return *prediction, None, None
        elif len(prediction) == (len(x) + 3):
            return *prediction,
        raise RuntimeError('invalid return format from theory function')

    def add_hline(self, y:float,
                  label:str="Theory prediction",
                  **styles):
        hline_data = {
            'y'     : y,
            'label' : label,
            'styles': styles
        }
        self.hline_data.append(hline_data)
        self.legend_order.append(label)

    def draw_hlines(self, ax):
        for data in self.hline_data:
            h = ax.axhline(data['y'], label=data['label'], **data['styles'])
            self.update_legend_handles({data['label']: h})

    def draw_single_data(self, ax, data:pd.DataFrame,
                         shade_index:Optional[list[int]]=None,
                         target:Optional[str]=None,
                         data_keys:Optional[Iterable[str]]=None,
                         update_handle:bool=True):
        if shade_index is None:
            shade_index = []
        keys = self._resolve_data_keys(data_keys)
        hide_shaded = self.config['hide_shaded_data']
        df = data
        self._register_benchmarks(df)
        eps = self.config['sigma_width'] / 2
        handle_keys = {}
        for key in self.DATA_KEYS:
            handle_keys[key] = key if target is None else self.legend_data.format(target, key)
        painted = self._paint_order(keys)
        band_keys = [key for key in painted if self._is_band(key)]
        point_keys = [key for key in painted if not self._is_band(key)]
        # each object is drawn per benchmark and resolved under its own
        # '<dataset>.<benchmark>.<key>' domain, so a per-benchmark colour, label
        # or style override addresses a single row while everything not
        # overridden cascades through the dataset default ('<dataset>.*.<key>')
        # to the base. get_target_styles injects the target's colour (onto
        # 'facecolor' for a band, 'color' for a marker) and label together with
        # the styling. expected/observed are plain markers, one per benchmark --
        # independent points, no line between them.
        default_registered = False
        for index, (benchmark, limit) in enumerate(df.iterrows()):
            if (index in shade_index) and (hide_shaded):
                continue
            benchmark = str(benchmark)
            # per-benchmark handles keyed by the '<dataset>.<benchmark>.<key>'
            # domain; the default '<dataset>.<key>' entry the legend reads is the
            # first valid (drawn) row's handle, which -- unstyled -- carries the
            # top-level defaults
            row_handles = {}
            default_handles = {}
            for key in band_keys:
                lo, hi = self.column_map[key]
                domain = self._element_domain(key, dataset=target, benchmark=benchmark)
                styles = self.get_target_styles('fill_between', target=domain)
                handle = ax.fill_between(
                    [index - eps, index + eps], limit[lo], limit[hi], **styles)
                row_handles[domain] = handle
                if not default_registered:
                    default_handles[handle_keys[key]] = handle
            for key in point_keys:
                y = limit[self.column_map[key]]
                domain = self._element_domain(key, dataset=target, benchmark=benchmark)
                styles = self.get_target_styles('plot', target=domain)
                handle = ax.plot([index], [y], **styles)[0]
                row_handles[domain] = handle
                if not default_registered:
                    default_handles[handle_keys[key]] = handle
            if update_handle and row_handles:
                self.update_legend_handles(row_handles)
                if not default_registered:
                    self.update_legend_handles(default_handles)
                    default_registered = True
        shade_main_panel = self.config['shade_main_panel']
        if shade_index and shade_main_panel:
            # the shade spans the widest band's extent
            shade_lo, shade_hi = self.column_map['2sigma']
            for index, (benchmark, limit) in enumerate(df.iterrows()):
                if index not in shade_index:
                    continue
                shade_styles = self.get_target_styles(
                    'fill_between',
                    target=self._element_domain('shade', dataset=target,
                                                benchmark=str(benchmark)))
                ax.fill_between([index - eps, index + eps], limit[shade_lo], limit[shade_hi],
                                **shade_styles)

    def draw_comparison_data(self, ax,
                             reference_data:pd.DataFrame,
                             target_data:pd.DataFrame,
                             target:Optional[str]=None,
                             mode:Union[HistComparisonMode, str]="ratio",
                             ignore_index:bool=False,
                             compare_expected:bool=True,
                             compare_observed:bool=True,
                             compare_errorband:bool=False):
        mode = HistComparisonMode.parse(mode)
        comparison_data = target_data.copy()
        if ignore_index:
            comparison_data.index = reference_data.index
        cols = self._value_columns()
        if mode == HistComparisonMode.RATIO:
            if compare_errorband:
                raise ValueError('can not compare errorband when comparison mode is set to "ratio"')
            comparison_data.loc[:, cols] = comparison_data.loc[:, cols].divide(reference_data[cols], axis="index")
        elif mode == HistComparisonMode.DIFFERENCE:
            comparison_data.loc[:, cols] = comparison_data.loc[:, cols].subtract(reference_data[cols], axis="index")
        # the comparison panel keeps its own flags: compare_errorband defaults
        # off because a ratio cannot compare bands, so it cannot take the
        # every-key default that draw() does
        compared = {'expected': compare_expected, 'observed': compare_observed,
                    '1sigma': compare_errorband, '2sigma': compare_errorband}
        self.draw_single_data(ax, comparison_data,
                              target=target,
                              data_keys={key for key, drawn in compared.items() if drawn},
                              update_handle=False)

        # expand ylim according to data range
        target_cols = []
        if compare_expected:
            target_cols.append(self.column_map['expected'])
        if compare_observed:
            target_cols.append(self.column_map['observed'])
        if compare_errorband:
            for key in ('1sigma', '2sigma'):
                target_cols.extend(self.column_map[key])
        y = comparison_data[target_cols].values
        ylim = list(ax.get_ylim())
        if ylim[0] > np.min(y):
            ylim[0] = np.min(y)
        if ylim[1] < np.max(y):
            ylim[1] = np.max(y)
        ax.set_ylim(ylim)

    def get_theory_scale(self, df:Optional[pd.DataFrame]=None,
                         iloc:Optional[list[int]]=None, target:Optional[str]=None):
        if df is None:
            df = self.get_target_df(iloc=iloc, target=target)
        missing = [column for column in self._theory_columns if column not in df.columns]
        if missing:
            raise ValueError(f'theory parameter column(s) not found: {missing}')
        values = [df[column].values for column in self._theory_columns]
        # one call: the prediction, and its errors, come back together
        theory_scale, theory_errlo, theory_errhi = self.get_theory_prediction(*values)[-3:]
        df_theory = df.drop(columns=df.columns)
        df_theory['theory_scale'] = theory_scale
        df_theory['theory_errlo'] = theory_errlo
        df_theory['theory_errhi'] = theory_errhi
        return df_theory

    def get_target_df(self, iloc:Optional[list[int]]=None, target:Optional[str]=None):
        if target is None:
            df = self.data.copy()
        else:
            df = self.alt_data[target].copy()
        if iloc is not None:
            df = df.iloc[iloc]
        return df

    def draw_theory_points(self, ax, df:Optional[pd.DataFrame]=None,
                           iloc:Optional[list[int]]=None,
                           target:Optional[str]=None,
                           shade_index:Optional[list[int]]=None,
                           styles:Optional[dict]=None,
                           color:Optional[str]=None,
                           unc_styles:Optional[dict]=None,
                           unc_color:Optional[str]=None,
                           label:Optional[str]=None):
        if styles is None:
            # theory is one spanning artist, not per benchmark, so its domain
            # carries no benchmark component -- just '<dataset>.theory'
            styles = self.get_target_styles(
                'plot', target=self._element_domain('theory', dataset=target))
        else:
            styles = combine_dict(self.styles['plot'], styles)
        if color is None:
            color = self.get_target_color('theory', target)
        if unc_styles is None:
            unc_styles = self.get_target_styles(
                'fill_between',
                target=self._element_domain('theory_unc', dataset=target))
        else:
            unc_styles = combine_dict(unc_styles)
        if unc_color is None:
            unc_color = self.get_target_color('theory_unc', target)
        if label is None:
            label = self.get_target_label('theory', target)
        if shade_index is None:
            shade_index = []
        df_theory = self.get_theory_scale(df=df, iloc=iloc, target=target)
        nbenchmark = len(df_theory.index)
        eps = self.config['sigma_width'] / 2
        x = np.arange(nbenchmark)
        hide_shaded = self.config['hide_shaded_data']
        if hide_shaded:
            x = np.delete(x, shade_index)
        # overwrite the marker colors
        for color_key in ['markerfacecolor', 'markeredgecolor']:
            styles.setdefault(color_key, color)
        styles.setdefault('label', label)
        y = df_theory['theory_scale'].values[x]
        yerrlo = df_theory['theory_errlo'].values[x]
        yerrhi = df_theory['theory_errhi'].values[x]
        # draw errorbands
        handle_fill = None
        if (yerrlo[0] is not None) or (yerrhi[0] is not None):
            unc_styles['color'] = unc_color
            unc_styles.setdefault('label', label)
            for x_i, yerrlo_i, yerrhi_i in zip(x, yerrlo, yerrhi):
                handle_fill = ax.fill_between([x_i - eps, x_i + eps], yerrlo_i , yerrhi_i,
                                              **unc_styles)
        # draw the theory markers -- points, no line between benchmarks
        handle_line = ax.plot(x, y, **styles)[0]
        if handle_fill is None:
            handle = handle_line
        else:
            handle = (handle_fill, handle_line)
        self.update_legend_handles({'theory': handle})

    def draw(self, iloc:Optional[list[int]]=None,
             shade_index:Optional[list[int]]=None,
             xticklabels:Optional[list[str]]=None,
             logy:bool=False, xlabel:str="", ylabel:str="", ylim=None,
             scale_theory:bool=False,
             data_keys:Optional[Iterable[str]]=None,
             draw_theory:bool=False,
             alt_draw_options:Optional[dict]=None,
             comparison_options:Optional[dict]=None,
             legend_order:Optional[list[str]]=None):
        """
        Draw the limits for every benchmark point.

        Parameters
        ----------
        iloc : list[int], optional
            Positional selection of the benchmark points to draw. Defaults to
            all of them.
        shade_index : list[int], optional
            Positions of the benchmark points to shade.
        xticklabels : list[str], optional
            Tick label per benchmark point. Defaults to the point's position.
        logy : bool, default False
            Draw the y axis on a log scale.
        xlabel, ylabel : str, optional
            Axis labels.
        ylim : tuple, optional
            y-axis limits.
        scale_theory : bool, default False
            Scale the limits to the theory prediction.
        data_keys : iterable of str, optional
            The standard keys to draw, in any order — any subset of
            :attr:`UpperLimitBenchmarkPlot.DATA_KEYS`. Defaults to all of
            them. What is drawn is a set, so the order carries no meaning:
            the legend follows the order of ``DATA_KEYS``.
        draw_theory : bool, default False
            Draw the theory prediction.
        alt_draw_options : dict, optional
            Per-dataset draw options, keyed by the name the dataset was
            registered under in :meth:`add_alternative_data`. A dataset is
            drawn only if it is named here. Takes ``data_keys`` and
            ``scale_theory``, each defaulting to this call's value —
            e.g. ``{'alt': {'data_keys': ['expected']}}``.
        comparison_options : dict, optional
            Options for the comparison panel.
        legend_order : list[str], optional
            The legend entries to show, in order, named verbatim by their
            handle domain. Without it the legend follows the default order —
            every drawn key of every drawn dataset, the primary first, each
            represented by its first drawn benchmark. A name is a bare key
            ('expected'), a dataset's key ('alt.expected') or a single
            benchmark's ('primary.SM1.expected', 'alt.SM2.1sigma'); the primary
            dataset is named 'primary' only when an alternative dataset is also
            drawn. A wildcard is refused — a name selects one handle, not a set.

        Returns
        -------
        matplotlib.axes.Axes or tuple
            The main axes, or the main and ratio axes when
            `comparison_options` is given.

        Raises
        ------
        ValueError
            If `data_keys` holds a key that is not a standard key, or
            `legend_order` holds a wildcard.
        """
        if legend_order is not None:
            self._validate_legend_order(legend_order)
        # setup input data
        targets = [None]
        if alt_draw_options is not None:
            targets.extend(list(alt_draw_options.keys()))
        # like UpperLimit2DPlot, the primary is scoped 'primary' only once a
        # second dataset joins it; alone it stays bare ('<key>')
        primary_domain = self.PRIMARY_DOMAIN if len(targets) > 1 else None
        target_kwargs = {}
        nbenchmark = None
        for target in targets:
            target_kwargs[target] = {}
            df = self.get_target_df(iloc=iloc, target=target)
            if target is None:
                target_keys = data_keys
                target_scale_theory = scale_theory
            else:
                draw_options = alt_draw_options[target]
                target_keys = draw_options.get('data_keys', data_keys)
                target_scale_theory = draw_options.get('scale_theory', scale_theory)
            # resolved per dataset, so an unknown key is refused naming the
            # dataset that asked for it
            target_kwargs[target]['data_keys'] = self._resolve_data_keys(target_keys)
            if nbenchmark is None:
                nbenchmark = len(df.index)
            elif len(df.index) != nbenchmark:
                raise RuntimeError(f'main and alternative data ("{target}") have different number of benchmark points')
            if target_scale_theory:
                df_theory = self.get_theory_scale(df=df)
                df.loc[df_theory.index, ['scale']] = df_theory['theory_scale']
                cols = self._value_columns()
                df.loc[:, cols] = df.loc[:, cols].multiply(df.loc[:, 'scale'], axis="index")
            target_kwargs[target]['data'] = df

        if xticklabels is None:
            xticklabels = [str(i) for i in range(nbenchmark)]
        elif len(xticklabels) != nbenchmark:
            raise ValueError('number of xtick labels does not match the number of benchmark points')
        else:
            xticklabels = list(xticklabels)

        if comparison_options is not None:
            ax, ax_ratio = self.draw_frame(frametype='ratio', logy=logy)
        else:
            ax = self.draw_frame(frametype='single', logy=logy)
            ax_ratio = None

        eps = self.config['sigma_width'] / 2
        xmargin = self.config['xmargin']
        xlim = (0 - eps - xmargin, nbenchmark - 1 + eps + xmargin)
        self.draw_axis_components(ax, ylabel=ylabel, xlabel=xlabel, ylim=ylim, xlim=xlim)

        for target, kwargs in target_kwargs.items():
            domain = primary_domain if target is None else target
            self.draw_single_data(ax, **kwargs, target=domain,
                                  shade_index=shade_index)

        self.draw_hlines(ax)

        if comparison_options is not None:
            components = comparison_options.pop('components')
            for component in components:
                reference = component.pop('reference')
                target    = component.pop('target')
                kwargs    = combine_dict(component)
                if ('mode' not in kwargs) and ('mode' in comparison_options):
                    kwargs['mode'] = comparison_options['mode']
                self.draw_comparison_data(ax_ratio,
                                          target_kwargs[reference]['data'],
                                          target_kwargs[target]['data'],
                                          target=target,
                                          **kwargs)
            self.decorate_comparison_axis(ax, ax_ratio, **comparison_options)

            shade_comparison_panel = self.config['shade_comparison_panel']
            if (shade_index is not None) and shade_comparison_panel:
                transform = create_transform(transform_x='data', transform_y='axis')
                fill_styles = self.get_target_styles(
                    'fill_between', target=self._element_domain('shade'))
                fill_styles['transform'] = transform
                for index in shade_index:
                    ax_ratio.fill_between([index - eps, index + eps], 0, 1,
                                          **fill_styles)
        if draw_theory:
            self.draw_theory_points(ax, shade_index=shade_index)
        ax.set_xticks(np.arange(nbenchmark))
        ax.set_xticklabels(xticklabels, **self.get_target_styles('xticklabel'))

        # after draw_frame, which resets the order along with the rest of the
        # per-draw metadata; a caller's legend_order is taken verbatim (its
        # handles are already registered under their domains), otherwise the
        # default order is resolved from what was drawn
        if legend_order is not None:
            self.legend_order = list(legend_order)
        else:
            self.legend_order = self._resolve_legend_order(
                target_kwargs, draw_theory, primary_domain)

        handles, labels = self.get_legend_handles_labels()
        self.draw_legend(ax, handles, labels)

        if comparison_options is not None:
            return ax, ax_ratio

        return ax
