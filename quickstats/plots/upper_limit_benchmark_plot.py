from typing import Optional, Union
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from quickstats import mappings as mp
from quickstats.core.typing import ARRAY_TYPES
from quickstats.plots.template import create_transform
from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat, as_dataframe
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
        }
    }

    # The standard limit objects every dataset contributes, topmost first:
    # the order the default legend reads them in (whatever order a draw asked
    # for), and reversed, the order the canvas paints them so a wider band goes
    # down before the narrower one on top. Overrides the framework LEGEND_ORDER
    # (see AbstractPlot): _resolve_legend_order composes it across the drawn
    # datasets, building '<dataset>.<key>' itself because the dataset dimension
    # is variable. Also drives the data columns and key validation.
    LEGEND_ORDER = ('observed', 'expected', '1sigma', '2sigma')

    # a benchmark scopes its row's handles and its bare label_map key doubles as
    # its x-tick label, sharing the slot the standard limit objects label from;
    # so a benchmark may not be named after one: it would silently take that
    # legend prose as its tick label. Refuse the clash instead.
    RESERVED_NAMES = frozenset(LEGEND_ORDER) | {'theory'}

    DATA_FORMAT = DataFormat.ANY

    COLUMN_MAP = DEFAULT_LIMIT_COLUMN_MAP

    COLOR_MAP = {
        '2sigma' : 'hh:darkyellow',
        '1sigma' : 'hh:lightturquoise',
        'expected' : 'k',
        'observed' : 'k',
        'theory' : 'darkred',
        'theory_unc' : 'hh:darkpink'
    }

    LABEL_MAP = {
        '2sigma': r'Expected limit $\pm 2\sigma$',
        '1sigma': r'Expected limit $\pm 1\sigma$',
        'expected': r'Expected limit (95% CL)',
        'observed': r'Observed limit (95% CL)',
        'theory'  : r'Theory prediction'
    }

    CONFIG = {
        # x-axis margin beyond the outermost benchmarks, in benchmark units
        'xmargin': 0.3,
        # width of each benchmark's sigma band (and its shading), in
        # benchmark units; the benchmarks sit one unit apart
        'sigma_width': 0.6,
        # a shaded benchmark hides its data (markers and bands) rather than
        # drawing them under the shading
        'hide_shaded_data': True,
        # draw the shading of shaded_benchmarks on the main panel
        'shade_main_panel': True,
        # repeat that shading on the comparison panel
        'shade_comparison_panel': False,
        # draw a border around the band legend swatches (the framework's
        # shared legend-border option)
        'polygon_legend_border': True
    }

    @property
    def theory_func(self):
        return self._theory_func

    @property
    def theory_columns(self):
        """The data columns the theory function's parameters are read from."""
        return self._theory_columns

    def __init__(self, data:Union[pd.DataFrame, dict[str, pd.DataFrame]],
                 theory_func:Callable=None,
                 theory_columns:Optional[Iterable[str]]=None,
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict]=None,
                 column_map:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 config:Optional[dict]=None,
                 styles_map:Optional[dict]=None,
                 analysis_label_options:Optional[Union[dict, str]]=None,
                 template:Optional[Union[dict, str]]=None,
                 figure_index:Optional[int]=None,
                 verbosity:Union[int, str]='INFO'):
        """
        Parameters
        ----------
        data : pandas.DataFrame or dict[str, pandas.DataFrame]
            Upper limit data, one row per benchmark point, indexed by the
            benchmark names. The limits are read through
            :attr:`UpperLimitBenchmarkPlot.COLUMN_MAP`, which by default
            expects the expected limit in column '0', the sigma bands in
            columns '-2', '-1', '1', '2', and the observed limit in 'obs',
            the layout quickstats writes. Any further columns are the
            caller's, and are read only if named in `theory_columns`.

            A dict holds several datasets in that format, keyed by dataset
            name. Each dataset draws under its name as a styling domain
            (``'<dataset>.<benchmark>.<key>'`` in the maps below), the bare
            keys giving the shared defaults, and ``draw`` then requires the
            `datasets` selection.
        theory_func : callable, optional
            Theory prediction, called with one array per column named in
            `theory_columns`, used for drawing theory points and scaling
            limits to the prediction.
        theory_columns : iterable of str, optional
            The data columns holding the benchmark parameters, in the order
            `theory_func` takes them, e.g. ``('kl', 'kt')``. Required
            whenever `theory_func` is given. See
            :meth:`set_theory_function`.
        color_map : dict, optional
            Overrides for the standard colors, keyed by '2sigma', '1sigma',
            'expected', 'observed', 'theory' and 'theory_unc'. The keys follow
            a ``'<dataset>.<benchmark>.<key>'`` grammar, broad to narrow, with
            the outer levels dropped when they are not needed. A bare
            ``'expected'`` colors every dataset's expected everywhere; a
            single benchmark row of single-frame data is
            ``'<benchmark>.expected'``. With dict-form `data`, a dataset is
            addressed by its key: all of its benchmarks with a wildcard,
            ``'<dataset>.*.expected'`` (e.g. ``{'run2.*.expected': 'b'}``),
            and one of its benchmarks with
            ``'<dataset>.<benchmark>.expected'``, which, being more specific,
            overrides the wildcard. A key with no entry falls back through
            the bare keys to the standard color.
        column_map : dict, optional
            Overrides for the data column each standard key is read from,
            keyed by the standard key. A band is given as a (lower, upper)
            pair of column names, a point as a single name, e.g.
            ``{'observed': 'obs_run2'}``. An entry left out keeps its default.
            See :attr:`UpperLimitBenchmarkPlot.COLUMN_MAP`.
        label_map : dict, optional
            Overrides for the standard legend labels, keyed by '2sigma',
            '1sigma', 'expected', 'observed' and 'theory' under the same
            ``'<dataset>.<benchmark>.<key>'`` grammar as `color_map`, e.g.
            ``{'run2.*.expected': 'Run 2 expected'}``. A key with no entry
            falls back to the standard label. A bare ``'<benchmark>'`` key (a
            benchmark name) sets that benchmark's x-axis tick label, which
            otherwise defaults to the benchmark name itself.
        styles : dict or str, optional
            Global styles for plot elements.
        config : dict, optional
            Plot configuration overrides. The class-specific options,
            each documented at its default in
            :attr:`UpperLimitBenchmarkPlot.CONFIG`: ``xmargin`` (x-axis
            margin beyond the outermost benchmarks, in benchmark units),
            ``sigma_width`` (width of each benchmark's sigma band, in
            benchmark units), ``hide_shaded_data`` (a shaded benchmark
            hides its data rather than drawing under the shading),
            ``shade_main_panel`` / ``shade_comparison_panel`` (where the
            ``shaded_benchmarks`` shading is drawn), and
            ``polygon_legend_border`` (border around the band legend
            swatches). The framework options (``draw_legend``, ...) apply
            as well.
        styles_map : dict, optional
            Per-object style overrides, keyed by the standard key
            ('2sigma', '1sigma', 'expected', 'observed', 'theory',
            'theory_unc', 'shade') and then by the drawing artist
            ('fill_between' for a band or 'plot' for a marker). The keys follow
            the same ``'<dataset>.<benchmark>.<key>'`` grammar as `color_map`,
            e.g. ``{'run2.*.expected': {'plot': {'marker': 's'}}}``. See
            :attr:`UpperLimitBenchmarkPlot.STYLES_MAP`.
        analysis_label_options : dict or str, optional
            Options for analysis-label rendering.
        template : dict or str, optional
            Template configuration merged beneath the explicit options: the
            name of a class template (see :attr:`TEMPLATES`), the path to a
            configuration file (JSON, YAML or TOML), or a dict of override
            fragments (``styles``, ``styles_map``, ``color_map``,
            ``label_map``, ``config``).
        figure_index : int, optional
            Index of the matplotlib figure to draw on.
        verbosity : int or str, default 'INFO'
            Logging verbosity.
        """
        # merged up the MRO, as COLOR_MAP and LABEL_MAP are, so a subclass
        # renaming one column keeps the rest rather than replacing the map
        self.column_map = mp.merge_classattr(type(self), 'COLUMN_MAP', copy=True)
        self.column_map &= column_map
        super().__init__(data=data,
                         color_map=color_map,
                         label_map=label_map,
                         styles=styles, config=config,
                         styles_map=styles_map,
                         analysis_label_options=analysis_label_options,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)
        self.set_theory_function(theory_func, theory_columns)

    @staticmethod
    def parse_dataset(data:pd.DataFrame) -> pd.DataFrame:
        """Return a copy of `data`, so that the drawn limits are unaffected by
        later edits to the caller's frame."""
        return as_dataframe(data).copy()

    def register_data_names(self, data) -> None:
        """
        Declare the dataset names of dict-form data as naming atoms.

        Each key scopes its dataset's domains (the outermost component of
        ``'<dataset>.<benchmark>.<key>'``), so it is split and matched: an
        atom, refused when it carries a grammar character or is already
        taken by another role. Single-frame data names nothing.
        """
        self._unregister_names('dataset')
        if isinstance(data, dict):
            for name in data:
                self._register_name(name, 'dataset')

    @staticmethod
    def _element_domain(key:str, dataset:Optional[str]=None,
                        benchmark:Optional[str]=None) -> str:
        """
        The resolution domain for a drawn object: broad to narrow.

        The object's ``key`` is scoped by its ``dataset`` and, when the object
        is drawn per benchmark, its ``benchmark``: ``'<dataset>.<benchmark>.<key>'``,
        in the dataset, in the benchmark row, the keyed object. The dataset sits
        outermost, matching every other plot class, and single-frame data
        leaves it off: its rows are addressed directly as
        ``'<benchmark>.<key>'``, and its defaults as the bare ``'<key>'``.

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
        transient: bound by the draw rather than declared by a caller.
        """
        for benchmark in df.index:
            self._register_name(str(benchmark), 'benchmark', transient=True)

    @staticmethod
    def _benchmark_union(frames:Iterable[pd.DataFrame]) -> list[str]:
        """
        The benchmark points across `frames`, in first-seen order.

        Datasets are matched by benchmark *name*, not by position, so the axis
        is the union of their indices rather than a shared length: the first
        drawn dataset's rows first, then any benchmark a later dataset
        introduces. ``dict.fromkeys`` de-duplicates while preserving
        first-seen order.
        """
        return list(dict.fromkeys(
            str(benchmark) for frame in frames for benchmark in frame.index))

    @staticmethod
    def _per_dataset(option, dataset:str, default=None):
        """
        Resolve a per-draw option for one dataset.

        A plain value applies to every dataset; a dict keyed by dataset name
        applies per dataset, a dataset it does not name taking `default`. The
        dict form is unambiguous because these options' plain values (a
        data-key sequence, a bool) are never themselves dicts.
        """
        if isinstance(option, dict):
            return option.get(dataset, default)
        return option

    @staticmethod
    def _check_dataset_options(drawn:list[Optional[str]], **options) -> None:
        """
        Refuse a per-dataset option that names a dataset not drawn.

        A ``{dataset: value}`` option only reaches a dataset that is drawn, so a
        name outside `drawn` is a mistake (a typo, or a dataset excluded by
        ``datasets=``) and is raised on rather than silently ignored. With
        single-frame data there is no dataset name to key on, so the dict
        form itself is refused.
        """
        for name, option in options.items():
            if not isinstance(option, dict):
                continue
            if drawn == [None]:
                raise ValueError(
                    f'{name} is keyed by dataset name, which applies to '
                    'dict-form data only; pass a plain value for '
                    'single-frame data'
                )
            unknown = [dataset for dataset in option if dataset not in drawn]
            if unknown:
                raise ValueError(
                    f'{name} names dataset(s) not drawn: {sorted(unknown)}; '
                    f'drawn datasets are {drawn}'
                )

    def _resolve_datasets(self, datasets:Optional[list[str]]) -> list[Optional[str]]:
        """
        Resolve a ``datasets=`` selection against the data.

        Single-frame data holds one unnamed dataset, so `datasets` must be
        left as ``None`` and the frame draws under the null domain (bare
        keys). Dict-form data requires the selection: `datasets` names the
        dict keys to draw, in order, and each drawn dataset takes its key
        as its styling domain.
        """
        if not isinstance(self.data, dict):
            if datasets is not None:
                raise ValueError(
                    'datasets= applies to dict-form data only; single-frame '
                    'data holds one unnamed dataset'
                )
            return [None]
        if datasets is None:
            raise ValueError(
                'dict-form data requires datasets=: the datasets to draw, '
                f'in order, chosen from {list(self.data)}'
            )
        return self._resolve_selection(datasets, list(self.data), 'dataset')

    def _paint_order(self, keys:Iterable[str]) -> list[str]:
        """
        Order the requested keys back to front.

        ``LEGEND_ORDER`` lists the objects topmost first, which is the order the
        legend reads them in; the canvas is painted in the opposite one, so a
        wider band goes down before the narrower band that sits on it.
        """
        return [key for key in reversed(self.LEGEND_ORDER) if key in keys]

    def _is_band(self, key:str) -> bool:
        """Whether a key is drawn from a pair of columns rather than one."""
        return isinstance(self.column_map[key], ARRAY_TYPES)

    def _value_columns(self) -> list[str]:
        """Every data column a limit is read from, a band contributing both."""
        columns = []
        for key in self.LEGEND_ORDER:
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
            :attr:`UpperLimitBenchmarkPlot.LEGEND_ORDER`.

        Returns
        -------
        frozenset[str]
            The requested keys. Order carries no meaning: what is drawn is a
            set, and the legend follows the order of ``LEGEND_ORDER``.

        Raises
        ------
        ValueError
            If a key is not one of ``LEGEND_ORDER``.
        """
        if data_keys is None:
            return frozenset(self.LEGEND_ORDER)
        if isinstance(data_keys, str):
            data_keys = (data_keys,)
        keys = frozenset(data_keys)
        unknown = keys - frozenset(self.LEGEND_ORDER)
        if unknown:
            raise ValueError(
                f'unknown data key(s) {sorted(unknown)}; the standard keys are '
                f'{list(self.LEGEND_ORDER)}'
            )
        return keys

    def _resolve_legend_order(self, dataset_kwargs:dict,
                              draw_theory:bool) -> list[str]:
        """
        Resolve the default legend order from what a draw actually draws.

        A draw chooses its datasets through ``datasets`` and its keys through
        ``data_keys``, so the order can only be settled once those are known. It
        names the default '<dataset>.<key>' entry of each drawn key of each
        drawn dataset, in draw order, so a dataset does not draw unlabelled,
        followed by any framework-registered artist (``add_hline``, ...)
        under its own name so an added, labelled one is shown.

        Parameters
        ----------
        dataset_kwargs : dict
            The per-dataset draw options, keyed by dataset name (``None``
            for single-frame data's one dataset, whose keys stay bare).
        draw_theory : bool
            Whether this draw draws the theory prediction.

        Returns
        -------
        list[str]
            The default legend keys this draw registers, in display order.
        """
        order = []
        for domain, kwargs in dataset_kwargs.items():
            keys = kwargs['data_keys']
            order.extend(
                key if domain is None else self.legend_data.format(domain, key)
                for key in self.LEGEND_ORDER if key in keys
            )
        if draw_theory:
            order.append('theory')
        # artists registered through the framework (add_hline, ...) draw under
        # their own name; list them last so an added, labelled one appears
        order.extend(name for name in self._artists
                     if not name.startswith('_') and name not in order)
        return order

    @staticmethod
    def _validate_legend_order(legend_order:Iterable[str]) -> None:
        """
        Reject a wildcard in a caller's legend order.

        A ``legend_order`` names specific handles verbatim: a bare key
        ('expected'), a dataset's key ('run2.expected') or a single
        benchmark's ('run2.SM2.1sigma'). A wildcard would name a set rather
        than one handle, so it is refused.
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
            the function takes them, e.g. ``('kl', 'kt')``. A bare string is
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

    def draw_single_data(self, ax, data:pd.DataFrame,
                         shaded_benchmarks:Optional[list[str]]=None,
                         target:Optional[str]=None,
                         data_keys:Optional[Iterable[str]]=None,
                         benchmarks:Optional[list[str]]=None,
                         update_handle:bool=True):
        keys = self._resolve_data_keys(data_keys)
        hide_shaded = self.config['hide_shaded_data']
        df = data
        # the benchmark axis and its order are `benchmarks`; a row's x position
        # is its index there, and a row whose name is off the axis is skipped. A
        # standalone call with no axis falls back to this frame's own row order.
        if benchmarks is None:
            benchmarks = [str(benchmark) for benchmark in df.index]
        positions = {name: index for index, name in enumerate(benchmarks)}
        shaded = set(shaded_benchmarks or [])
        self._register_benchmarks(df)
        eps = self.config['sigma_width'] / 2
        handle_keys = {}
        for key in self.LEGEND_ORDER:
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
        # the styling. expected/observed are plain markers, one per benchmark:
        # independent points, no line between them.
        default_registered = False
        for benchmark, limit in df.iterrows():
            benchmark = str(benchmark)
            if benchmark not in positions:
                # not on the drawn axis (deselected by benchmarks=): skip it
                continue
            index = positions[benchmark]
            if (benchmark in shaded) and hide_shaded:
                continue
            # per-benchmark handles keyed by the '<dataset>.<benchmark>.<key>'
            # domain; the default '<dataset>.<key>' entry the legend reads is the
            # first valid (drawn) row's handle: the same artist, so it carries
            # whatever styling that row resolved (per-benchmark overrides included)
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
        if shaded and shade_main_panel:
            # the shade spans the widest band's extent
            shade_lo, shade_hi = self.column_map['2sigma']
            for benchmark, limit in df.iterrows():
                benchmark = str(benchmark)
                if (benchmark not in positions) or (benchmark not in shaded):
                    continue
                index = positions[benchmark]
                shade_styles = self.get_target_styles(
                    'fill_between',
                    target=self._element_domain('shade', dataset=target,
                                                benchmark=benchmark))
                ax.fill_between([index - eps, index + eps], limit[shade_lo], limit[shade_hi],
                                **shade_styles)

    def draw_comparison_data(self, ax,
                             reference_data:pd.DataFrame,
                             target_data:pd.DataFrame,
                             target:Optional[str]=None,
                             benchmarks:Optional[list[str]]=None,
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
                              benchmarks=benchmarks,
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
                         dataset:Optional[str]=None):
        if df is None:
            df = self.get_target_df(dataset)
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

    def get_target_df(self, dataset:Optional[str]=None):
        """A copy of a dataset's frame: ``None`` names single-frame data's
        one dataset, a dict key one of dict-form data's."""
        if dataset is None:
            if isinstance(self.data, dict):
                raise ValueError(
                    'dict-form data holds named datasets; pass one of '
                    f'{list(self.data)}'
                )
            return self.data.copy()
        if not isinstance(self.data, dict):
            raise ValueError(
                'single-frame data holds one unnamed dataset; pass '
                'dataset=None'
            )
        return self.data[dataset].copy()

    def draw_theory_points(self, ax, df:Optional[pd.DataFrame]=None,
                           target:Optional[str]=None,
                           shaded_benchmarks:Optional[list[str]]=None,
                           benchmarks:Optional[list[str]]=None,
                           styles:Optional[dict]=None,
                           color:Optional[str]=None,
                           unc_styles:Optional[dict]=None,
                           unc_color:Optional[str]=None,
                           label:Optional[str]=None):
        # theory is one spanning artist, not per benchmark, so its domain
        # carries no benchmark component, just '<dataset>.theory'; explicit
        # styles layer on top of the resolved domain styles
        base_styles = self.get_target_styles(
            'plot', target=self._element_domain('theory', dataset=target))
        styles = base_styles if styles is None else combine_dict(base_styles, styles)
        if color is None:
            color = self.get_target_color('theory', target)
        base_unc_styles = self.get_target_styles(
            'fill_between',
            target=self._element_domain('theory_unc', dataset=target))
        unc_styles = (base_unc_styles if unc_styles is None
                      else combine_dict(base_unc_styles, unc_styles))
        if unc_color is None:
            unc_color = self.get_target_color('theory_unc', target)
        if label is None:
            label = self.get_target_label('theory', target)
        # theory is one shared prediction; `target` is only its styling domain
        df_theory = self.get_theory_scale(df=df)
        eps = self.config['sigma_width'] / 2
        hide_shaded = self.config['hide_shaded_data']
        # theory rows are placed by benchmark name, like the limits; a standalone
        # call with no axis falls back to this frame's own order
        if benchmarks is None:
            benchmarks = [str(benchmark) for benchmark in df_theory.index]
        positions = {name: index for index, name in enumerate(benchmarks)}
        shaded = set(shaded_benchmarks or [])
        # x holds each drawn row's axis position; keep is its row index into the
        # value arrays. A row off the axis, or shaded, is skipped
        xs, keep = [], []
        for row_index, benchmark in enumerate(df_theory.index):
            benchmark = str(benchmark)
            if benchmark not in positions:
                continue
            if hide_shaded and (benchmark in shaded):
                continue
            xs.append(positions[benchmark])
            keep.append(row_index)
        x = np.array(xs, dtype=int)
        # overwrite the marker colors
        for color_key in ['markerfacecolor', 'markeredgecolor']:
            styles.setdefault(color_key, color)
        styles.setdefault('label', label)
        y = df_theory['theory_scale'].values[keep]
        yerrlo = df_theory['theory_errlo'].values[keep]
        yerrhi = df_theory['theory_errhi'].values[keep]
        # draw errorbands
        handle_fill = None
        if len(keep) and ((yerrlo[0] is not None) or (yerrhi[0] is not None)):
            unc_styles['color'] = unc_color
            unc_styles.setdefault('label', label)
            for x_i, yerrlo_i, yerrhi_i in zip(x, yerrlo, yerrhi):
                handle_fill = ax.fill_between([x_i - eps, x_i + eps], yerrlo_i , yerrhi_i,
                                              **unc_styles)
        # draw the theory markers: points, no line between benchmarks
        handle_line = ax.plot(x, y, **styles)[0]
        if handle_fill is None:
            handle = handle_line
        else:
            handle = (handle_fill, handle_line)
        self.update_legend_handles({'theory': handle})

    def draw(self,
             # selection, broad to narrow: <dataset>.<benchmark>.<key>
             datasets:Optional[list[str]]=None,
             benchmarks:Optional[list[str]]=None,
             data_keys:Optional[Union[Iterable[str], dict]]=None,
             # theory prediction
             draw_theory:bool=False,
             scale_theory:Union[bool, dict]=False,
             # shading
             shaded_benchmarks:Optional[list[str]]=None,
             # axes
             xlabel:str="", ylabel:str="",
             xticklabels:Optional[list[str]]=None,
             ylim=None, logy:bool=False,
             # legend and comparison panel
             legend_order:Optional[list[str]]=None,
             comparison_options:Optional[dict]=None):
        """
        Draw the limits for every benchmark point.

        Parameters
        ----------
        datasets : list[str], optional
            The datasets to draw, in order, selected by name. Single-frame
            data holds one unnamed dataset: leave this as ``None`` (the
            default) and the frame draws under bare keys. Dict-form data
            requires the selection: name the dict keys to draw, e.g.
            ``datasets=['nominal', 'run2']``; each drawn dataset takes its
            key as its styling domain. A name that is not a dict key raises.
        benchmarks : list[str], optional
            The benchmark points to draw, in order, selected by name. Datasets
            are matched by benchmark name, so the axis is the first-seen union
            of the drawn datasets' indices (in draw order) and a dataset may
            cover any subset of it: a dataset missing some benchmarks draws the
            ones it has, and one covering none is warned about rather than
            failing the plot. Defaults to the whole union. A requested benchmark
            present in no drawn dataset raises. To draw a positional subset,
            name the rows explicitly, e.g. ``benchmarks=list(data.index[[0, 2]])``.
        data_keys : iterable of str or dict, optional
            The standard keys to draw, in any order: any subset of
            :attr:`UpperLimitBenchmarkPlot.LEGEND_ORDER`. Defaults to all of
            them. What is drawn is a set, so the order carries no meaning:
            the legend follows the order of ``LEGEND_ORDER``. With dict-form
            data, a dict keyed by dataset name selects keys per dataset (one
            it does not name draws all), e.g. ``{'run2': ['expected']}``
            narrows only that dataset. A per-dataset dict naming a dataset
            that is not drawn raises.
        draw_theory : bool, default False
            Draw the theory prediction.
        scale_theory : bool or dict, default False
            Scale the limits to the theory prediction. A bool applies to every
            drawn dataset; with dict-form data, a dict keyed by dataset name
            applies per dataset, one it does not name defaulting to
            ``False``; ``{'run2': True}`` scales only that dataset.
        shaded_benchmarks : list[str], optional
            The benchmark points to shade, selected by name; a name not among
            the drawn benchmarks raises. Defaults to none.
        xlabel, ylabel : str, optional
            Axis labels.
        xticklabels : list[str], optional
            An explicit tick label for every benchmark point, overriding the
            per-benchmark resolution (its length must match the drawn points).
            When omitted, each benchmark's tick label resolves through
            ``label_map['<benchmark>']``, falling back to the benchmark name.
        ylim : tuple, optional
            y-axis limits.
        logy : bool, default False
            Draw the y axis on a log scale.
        legend_order : list[str], optional
            The legend entries to show, in order, named verbatim by their
            handle domain. Without it the legend follows the default order:
            every drawn key of every drawn dataset, in draw order, each
            represented by its first drawn benchmark. A name is a bare key
            for single-frame data ('expected'), a dataset's key for
            dict-form data ('run2.expected') or a single benchmark's
            ('run2.SM2.1sigma'). A wildcard is refused: a name selects one
            handle, not a set.
        comparison_options : dict, optional
            Options for the comparison panel.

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
        # setup input data. Dict-form data selects and orders its datasets by
        # name; single-frame data resolves to the one unnamed dataset (None,
        # the null styling domain). Each per-dataset option may be a plain
        # value (every dataset) or, for dict-form data, a dict keyed by
        # dataset name, its keys checked against the drawn ones.
        datasets = self._resolve_datasets(datasets)
        self._check_dataset_options(datasets, data_keys=data_keys, scale_theory=scale_theory)
        dataset_kwargs = {}
        for name in datasets:
            dataset_kwargs[name] = {}
            df = self.get_target_df(name)
            dataset_keys = self._per_dataset(data_keys, name)
            dataset_scale = self._per_dataset(scale_theory, name, default=False)
            # resolved per dataset, so an unknown key is refused naming the
            # dataset that asked for it
            dataset_kwargs[name]['data_keys'] = self._resolve_data_keys(dataset_keys)
            if dataset_scale:
                df_theory = self.get_theory_scale(df=df)
                df.loc[df_theory.index, ['scale']] = df_theory['theory_scale']
                cols = self._value_columns()
                df.loc[:, cols] = df.loc[:, cols].multiply(df.loc[:, 'scale'], axis="index")
            dataset_kwargs[name]['data'] = df

        # datasets are matched by benchmark name, not by position: the axis is
        # the first-seen union of the drawn datasets' indices, and benchmarks=
        # selects and orders it; a requested benchmark in no dataset is unknown
        # and raises. Built from the theory-scaled frames.
        known_benchmarks = self._benchmark_union(
            kwargs['data'] for kwargs in dataset_kwargs.values())
        # a benchmark name is the string form of an index value (the axis is
        # built stringified), so an integer index, the common numbered layout,
        # is named as 1 or '1' alike
        if benchmarks is not None:
            benchmarks = [str(benchmark) for benchmark in benchmarks]
        benchmarks = self._resolve_selection(benchmarks, known_benchmarks, 'benchmark')
        if not benchmarks:
            raise RuntimeError('no benchmark points to draw')
        nbenchmark = len(benchmarks)
        # the resolved benchmarks are the x-axis, in order: a row's position is
        # its index there. Shading names rows too; a name not among the drawn
        # benchmarks is refused.
        shaded_benchmarks = [str(benchmark) for benchmark in (shaded_benchmarks or [])]
        unknown = [name for name in shaded_benchmarks if name not in benchmarks]
        if unknown:
            raise ValueError(
                f'unknown benchmark(s) to shade: {sorted(unknown)}; '
                f'drawn benchmarks are {benchmarks}'
            )
        # a dataset that covers none of the selected benchmarks draws nothing:
        # warn, rather than fail the whole plot on it
        drawn_benchmarks = set(benchmarks)
        for name, kwargs in dataset_kwargs.items():
            if not any(str(benchmark) in drawn_benchmarks for benchmark in kwargs['data'].index):
                self.stdout.warning(
                    f'dataset "{name}" contains none of the selected benchmark '
                    'points; nothing is drawn for it.')

        if xticklabels is None:
            # each benchmark's tick label resolves through label_map by name,
            # falling back to the benchmark name itself (as ForestPlot's rows
            # do); an explicit xticklabels= overrides the whole axis
            xticklabels = [self.get_target_label(benchmark) or benchmark
                           for benchmark in benchmarks]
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

        for name, kwargs in dataset_kwargs.items():
            self.draw_single_data(ax, **kwargs, target=name,
                                  shaded_benchmarks=shaded_benchmarks, benchmarks=benchmarks)

        if comparison_options is not None:
            # a deep copy: the options are consumed destructively below, and
            # the caller's dict must stay reusable for another draw
            comparison_options = combine_dict(comparison_options)
            if 'components' not in comparison_options:
                raise ValueError(
                    "comparison_options is missing the 'components' key: a "
                    "list of {'reference': <dataset>, 'target': <dataset>} "
                    "entries, one per comparison curve"
                )
            components = comparison_options.pop('components')
            for component in components:
                for required in ('reference', 'target'):
                    if required not in component:
                        raise ValueError(
                            f'comparison component is missing the "{required}" '
                            'key (a drawn dataset name)'
                        )
                    if component[required] not in dataset_kwargs:
                        raise ValueError(
                            f'comparison component {required} '
                            f'{component[required]!r} is not a drawn dataset; '
                            f'drawn datasets are {list(dataset_kwargs)}'
                        )
                reference = component.pop('reference')   # dataset name
                compared  = component.pop('target')      # dataset name
                kwargs    = combine_dict(component)
                if ('mode' not in kwargs) and ('mode' in comparison_options):
                    kwargs['mode'] = comparison_options['mode']
                self.draw_comparison_data(ax_ratio,
                                          dataset_kwargs[reference]['data'],
                                          dataset_kwargs[compared]['data'],
                                          target=compared,
                                          benchmarks=benchmarks,
                                          **kwargs)
            self.decorate_comparison_axis(ax, ax_ratio, **comparison_options)

            shade_comparison_panel = self.config['shade_comparison_panel']
            if shaded_benchmarks and shade_comparison_panel:
                transform = create_transform(transform_x='data', transform_y='axis')
                fill_styles = self.get_target_styles(
                    'fill_between', target=self._element_domain('shade'))
                fill_styles['transform'] = transform
                for name in shaded_benchmarks:
                    index = benchmarks.index(name)
                    ax_ratio.fill_between([index - eps, index + eps], 0, 1,
                                          **fill_styles)
        if draw_theory:
            # theory is one shared prediction, not a dataset's: its parameter
            # columns are read from the drawn frames (first-seen per
            # benchmark) and its styling stays on the bare 'theory' domain
            frames = [kwargs['data'] for kwargs in dataset_kwargs.values()]
            theory_df = frames[0] if len(frames) == 1 else (
                pd.concat(frames)
                .loc[lambda joined: ~joined.index.duplicated(keep='first')]
            )
            self.draw_theory_points(ax, df=theory_df,
                                    shaded_benchmarks=shaded_benchmarks,
                                    benchmarks=benchmarks)
        ax.set_xticks(np.arange(nbenchmark))
        ax.set_xticklabels(xticklabels, **self.get_target_styles('xticklabel'))

        # draw artists registered through the framework (add_hline, ...) on every
        # panel by their axis_index, so a ratio-panel reference line is not lost
        self.finalize()

        # after draw_frame, which resets the order along with the rest of the
        # per-draw metadata; a caller's legend_order is taken verbatim (its
        # handles are already registered under their domains), otherwise the
        # default order is resolved from what was drawn
        if legend_order is not None:
            self.legend_order = list(legend_order)
        else:
            self.legend_order = self._resolve_legend_order(
                dataset_kwargs, draw_theory)

        # legend handles come from the registry, ordered by self.legend_order;
        # a single legend on the main panel (the ratio panel carries none)
        if self.config['draw_legend']:
            self.draw_legend(ax)

        if comparison_options is not None:
            return ax, ax_ratio

        return ax
