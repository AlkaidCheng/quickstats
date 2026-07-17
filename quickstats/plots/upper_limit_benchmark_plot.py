from typing import Optional, Union
from collections.abc import Callable, Iterable

from matplotlib.container import ErrorbarContainer
from matplotlib.legend_handler import HandlerErrorbar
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
        'errorbar': {
            'linestyle': 'none',
            'marker': 'o',
            'capsize': 0.0,
            'markersize': 8
        }
    }

    # Per-object style defaults, resolved through ``get_target_styles`` keyed by
    # the standard key and the drawing artist. Alternative-dataset
    # overrides live under the dataset's domain-qualified key
    # (``'<target>.<key>'``) and carry only the differences from the base
    # per-object styling, mirroring how COLOR_MAP / LABEL_MAP scope their
    # alternative-dataset entries.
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
            'errorbar': {
                'elinestyle': 'None',
                'elinewidth': 1,
                'markerfacecolor': 'None',
                'marker': 'o'
            }
        },
        'observed': {
            'errorbar': {
                'elinestyle': 'None',
                'elinewidth': 1,
                'marker': 'o'
            }
        },
        'theory': {
            'errorbar': {
                'elinestyle': 'None',
                'elinewidth': 1,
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
        # default overrides for the alternative dataset domain 'alt'
        'alt.expected': {
            'errorbar': {
                'marker': '^'
            }
        },
        'alt.observed': {
            'errorbar': {
                'marker': '^'
            }
        },
        'alt.shade': {
            'fill_between': {
                'hatch': '\\'
            }
        }
    }

    # Custom legend handler map for the errorbar limit markers.
    LEGEND_HANDLER_MAP = {
        ErrorbarContainer: HandlerErrorbar(xerr_size=1)
    }

    # The standard keys every dataset contributes, in legend order: the
    # topmost object first, which is the order the canvas is painted in
    # reversed. The main dataset registers them bare; an alternative dataset
    # registers them under its own domain ('<name>.<key>'). A draw selects any
    # subset of them; this order is what the legend follows, whatever order
    # they were asked for in.
    DATA_KEYS = ('observed', 'expected', '1sigma', '2sigma')

    COLUMN_MAP = DEFAULT_LIMIT_COLUMN_MAP

    COLOR_MAP = {
        '2sigma' : 'hh:darkyellow',
        '1sigma' : 'hh:lightturquoise',
        'expected' : 'k',
        'observed' : 'k',
        'alt.2sigma' : '#ffcc00',
        'alt.1sigma' : '#00cc00',
        'alt.expected': 'r',
        'alt.observed': 'r',
        'theory' : 'darkred',
        'theory_unc' : 'hh:darkpink'
    }

    LABEL_MAP = {
        '2sigma': r'Expected limit $\pm 2\sigma$',
        '1sigma': r'Expected limit $\pm 1\sigma$',
        'expected': r'Expected limit (95% CL)',
        'observed': r'Observed limit (95% CL)',
        'alt.2sigma': r'Alt. Expected limit $\pm 2\sigma$',
        'alt.1sigma': r'Alt. Expected limit $\pm 1\sigma$',
        'alt.expected': r'Alt. Expected limit (95% CL)',
        'alt.observed': r'Alt. Observed limit (95% CL)',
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
            'expected', 'observed', 'theory' and 'theory_unc'. Colors of an
            alternative dataset are remapped with keys scoped to the
            dataset's domain, ``'<target>.<key>'``, where target is the
            domain the dataset is registered under in
            :meth:`add_alternative_data` —
            e.g. ``{'alt.expected': 'b'}``. A key without a domain-scoped
            entry falls back to the standard color; defaults are provided
            for the default domain 'alt'.
        column_map : dict, optional
            Overrides for the data column each standard key is read from,
            keyed by the standard key. A band is given as a (lower, upper)
            pair of column names, a point as a single name — e.g.
            ``{'observed': 'obs_run2'}``. An entry left out keeps its default.
            See :attr:`UpperLimitBenchmarkPlot.COLUMN_MAP`.
        label_map : dict, optional
            Overrides for the standard legend labels. The standard keys are
            '2sigma', '1sigma', 'expected', 'observed' and 'theory'. Labels
            of an alternative dataset are remapped with keys scoped to the
            dataset's domain, ``'<target>.<key>'`` — e.g.
            ``{'alt.expected': 'Run 2 expected'}``. A key without a
            domain-scoped entry falls back to the standard label; defaults
            are provided for the default domain 'alt'.
        styles : dict or str, optional
            Global styles for plot elements.
        config : dict, optional
            Plot configuration overrides. See
            :attr:`UpperLimitBenchmarkPlot.CONFIG`.
        styles_map : dict, optional
            Per-object style overrides, keyed by the standard key
            ('2sigma', '1sigma', 'expected', 'observed', 'theory',
            'theory_unc', 'shade') and then by the drawing artist
            ('fill_between' or 'errorbar'). Alternative-dataset overrides
            are scoped to the dataset's domain, ``'<target>.<key>'`` — e.g.
            ``{'alt.expected': {'errorbar': {'marker': 's'}}}``. See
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
        pass them keyed by the standard key and the dataset domain is
        prepended automatically (``'<name>.<key>'``). Equivalently, the
        domain-qualified keys can be supplied to the constructor directly. Base
        keys not overridden fall back to the domain-scoped class defaults
        (provided for the default domain ``'alt'``) and then to the standard
        styling.

        Parameters
        ----------
        data : pandas.DataFrame
            Limit data in the same format as the primary data.
        name : str, default "alt"
            Name of the dataset; also the ``target`` domain it registers under
            in the color, label and styles maps. The class ships defaults for
            the default domain ``'alt'``.
        color_map : dict, optional
            Color overrides for this dataset, keyed by the standard key
            ('2sigma', '1sigma', 'expected', 'observed', ...). Stored under the
            dataset's domain (``'<name>.<key>'``).
        label_map : dict, optional
            Legend-label overrides for this dataset, keyed by the standard
            key. Stored under the dataset's domain (``'<name>.<key>'``).
        styles_map : dict, optional
            Per-object style overrides for this dataset, keyed by the standard
            key and then by the drawing artist ('fill_between' or
            'errorbar') — the same structure as the constructor's
            ``styles_map``. Stored under the dataset's domain
            (``'<name>.<key>'``).
        """
        # the dataset qualifies every domain it contributes ('<name>.<key>' in
        # the colour, label, styles and legend maps), so it is split and
        # matched: an atom. Registered before the data is stored, so a refused
        # name leaves nothing behind.
        self._register_name(name, 'dataset')
        self.alt_data[name] = data
        if color_map is not None:
            for key, color in color_map.items():
                self.color_map[self.color_map.format(name, key)] = color
        if label_map is not None:
            for key, label in label_map.items():
                self.label_map[self.label_map.format(name, key)] = label
        if styles_map is not None:
            self.update_styles_map({
                self.styles_map.format(name, key): style
                for key, style in styles_map.items()
            })

    def _get_element_styles(self, artist:str, key:str,
                            target:Optional[str]=None) -> dict:
        """
        Resolve a copy of the styles for a plot object.

        The base per-object styling is resolved for ``key`` (base entry +
        ``'<key>.<artist>'`` + ``styles_map[key][artist]``); when
        ``target`` is given, the dataset's domain overrides
        (``'<target>.<key>'``) are merged on top.
        """
        styles = self.get_target_styles(artist, target=key)
        if target is not None:
            domain = self.styles_map.format(target, key)
            override = self.get_target_styles(artist, target=domain, merge=False)
            if override:
                styles = combine_dict(styles, override)
        return styles

    def _register_benchmarks(self, df:pd.DataFrame) -> None:
        """
        Declare a frame's benchmarks as names.

        A benchmark scopes the handles of the row it names
        ('<benchmark>.1sigma'), so it is split and matched: an atom, and one
        that may carry neither the scope separator nor the wildcard. It comes
        from the index and is re-derived every draw, so it is transient —
        bound by the draw rather than declared by a caller.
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

    def _resolve_legend_order(self, target_kwargs:dict, draw_theory:bool) -> list[str]:
        """
        Resolve the legend order from what a draw actually draws.

        A draw chooses its datasets through ``alt_draw_options`` and its keys
        through the ``draw_*`` options, so the order can only be settled once
        those are known. An alternative dataset's handles register under its
        own domain ('<name>.<key>'), which the order has to name or the
        dataset draws unlabelled.

        Parameters
        ----------
        target_kwargs : dict
            The per-dataset draw options, keyed by dataset name (``None`` for
            the main dataset).
        draw_theory : bool
            Whether this draw draws the theory prediction.

        Returns
        -------
        list[str]
            The legend keys this draw registers, in display order.
        """
        order = []
        for target, kwargs in target_kwargs.items():
            keys = kwargs['data_keys']
            order.extend(
                key if target is None else self.legend_data.format(target, key)
                for key in self.DATA_KEYS if key in keys
            )
        if draw_theory:
            order.append('theory')
        return order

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
        nbenchmark = len(df.index)
        eps = self.config['sigma_width'] / 2
        handle_keys = {}
        for key in self.DATA_KEYS:
            handle_keys[key] = key if target is None else self.legend_data.format(target, key)
        painted = self._paint_order(keys)
        band_keys = [key for key in painted if self._is_band(key)]
        point_keys = [key for key in painted if not self._is_band(key)]
        band_styles = {}
        for key in band_keys:
            styles = self._get_element_styles('fill_between', key, target)
            # get_target_styles injects color_map[key] onto 'facecolor' for
            # fill artists; only the label fallback remains per-site
            styles.setdefault('label', self.get_target_label(key, target))
            band_styles[key] = styles
        default_band_registered = False
        for index, (benchmark, limit) in enumerate(df.iterrows()):
            if (index in shade_index) and (hide_shaded):
                continue
            row_handles = {}
            for key in band_keys:
                lo, hi = self.column_map[key]
                handle = ax.fill_between([index - eps, index + eps], limit[lo], limit[hi],
                                         **band_styles[key])
                row_handles[handle_keys[key]] = handle
            if update_handle and row_handles:
                # each row keeps its own sigma-band handles under its benchmark
                # domain ('<benchmark>.1sigma' / '.2sigma'); the first drawn row also
                # provides the default (un-scoped) '1sigma' / '2sigma' entry
                self.update_legend_handles(row_handles, domain=str(benchmark))
                if not default_band_registered:
                    self.update_legend_handles(row_handles)
                    default_band_registered = True
        x = np.arange(nbenchmark)
        if hide_shaded:
            x = np.delete(x, shade_index)
        for key in point_keys:
            column = self.column_map[key]
            styles = self._get_element_styles('errorbar', key, target)
            # get_target_styles injects color_map[key] onto 'color', which sets
            # the marker and errorbar colours (an explicit markerfacecolor in
            # the styles, e.g. 'None' for a hollow marker, still wins)
            elinestyle = styles.pop('elinestyle', None)
            y = df[column].values[x]
            styles.setdefault('label', self.get_target_label(key, target))
            if elinestyle in ['None', 'none', None]:
                handle = ax.errorbar(x=x, y=y, **styles)
            else:
                handle = ax.errorbar(x=x, y=y, xerr=eps, **styles)
                if elinestyle is not None:
                    handle[-1][0].set_linestyle(elinestyle)
            if update_handle:
                self.update_legend_handles({handle_keys[key]: handle})
        shade_main_panel = self.config['shade_main_panel']
        if (shade_index is not None) and (shade_main_panel):
            shade_styles = self._get_element_styles('fill_between', 'shade', target)
            # the shade spans the widest band's extent
            shade_lo, shade_hi = self.column_map['2sigma']
            for index, (benchmark, limit) in enumerate(df.iterrows()):
                if index not in shade_index:
                    continue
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
            styles = self._get_element_styles('errorbar', 'theory', target)
        else:
            styles = combine_dict(self.styles['errorbar'], styles)
        if color is None:
            color = self.get_target_color('theory', target)
        if unc_styles is None:
            unc_styles = self._get_element_styles('fill_between', 'theory_unc', target)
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
        # overwrite marker and errorbar colors
        for color_key in ['markerfacecolor', 'markeredgecolor', 'ecolor']:
            styles.setdefault(color_key, color)
        # overwrite the errorbar linestyle
        elinestyle = styles.pop('elinestyle', None)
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
        # draw values
        if elinestyle in ['None', 'none', None]:
            handle_line = ax.errorbar(x=x, y=y, **styles)
        else:
            handle_line = ax.errorbar(x=x, y=y, xerr=eps, **styles)
            if elinestyle is not None:
                handle_line[-1][0].set_linestyle(elinestyle)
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
             comparison_options:Optional[dict]=None):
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

        Returns
        -------
        matplotlib.axes.Axes or tuple
            The main axes, or the main and ratio axes when
            `comparison_options` is given.

        Raises
        ------
        ValueError
            If `data_keys` holds a key that is not a standard key.
        """
        # setup input data
        targets = [None]
        if alt_draw_options is not None:
            targets.extend(list(alt_draw_options.keys()))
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
            self.draw_single_data(ax, **kwargs, target=target,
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
                fill_styles = self._get_element_styles('fill_between', 'shade', None)
                fill_styles['transform'] = transform
                for index in shade_index:
                    ax_ratio.fill_between([index - eps, index + eps], 0, 1,
                                          **fill_styles)
        if draw_theory:
            self.draw_theory_points(ax, shade_index=shade_index)
        ax.set_xticks(np.arange(nbenchmark))
        ax.set_xticklabels(xticklabels, **self.get_target_styles('xticklabel'))

        # after draw_frame, which resets the order along with the rest of the
        # per-draw metadata
        self.legend_order = self._resolve_legend_order(target_kwargs, draw_theory)

        handles, labels = self.get_legend_handles_labels()
        self.draw_legend(ax, handles, labels,
                         handler_map=dict(self.LEGEND_HANDLER_MAP))

        if comparison_options is not None:
            return ax, ax_ratio

        return ax
