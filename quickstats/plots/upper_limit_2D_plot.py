from typing import Optional, Union
from collections.abc import Callable

import numpy as np
import pandas as pd

from matplotlib.axes import Axes

from quickstats import mappings as mp
from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat, as_dataframe
from quickstats.plots.artists import ErrorBand, Point
from quickstats.plots.limit_schema import DEFAULT_LIMIT_COLUMN_MAP
from quickstats.utils.common_utils import combine_dict
from quickstats.maths.interpolation import get_intervals_between_curves

class UpperLimit2DPlot(AbstractPlot):

    # the words the class leads a styles or colour key with, and does not
    # itself use as an artist or dataset name. A curve or highlight named
    # through add_curve / add_highlight takes that name as its styling
    # domain, and a dataset of dict-form data takes its key as the leading
    # component of its domains ('<dataset>.<key>'), so a name spelling a
    # limit line or band would take that object's styles and label.
    #
    # 'curve' and 'highlight' are absent deliberately: each is both an artist
    # kind, leading '<kind>.plot', and the default name of the artist of that
    # kind, which is how its label resolves. Reserving either would reject the
    # class's own default.
    RESERVED_NAMES = frozenset({
        'expected', 'observed', '1sigma', '2sigma',
    })

    DATA_FORMAT = DataFormat.ANY
    # the predominant use is one dataset; extra datasets are opt-in
    # comparisons, so a draw of dict-form data must name what it wants
    DATASETS_REQUIRED = True

    # the data column each standard key is read from, declared once in
    # plots/limit_schema.py and shared with the other limit plots. A band is a
    # (lower, upper) pair of column names, a point a single name. Overridden
    # per key through the column_map option.
    COLUMN_MAP = DEFAULT_LIMIT_COLUMN_MAP

    STYLES = {
        'axis':{
            'tick_bothsides': False
        },
        'errorbar': {
            "linewidth": 1,
            "markersize": 5,
            "marker": 'o',
        },
        'annotate': {
            "fontsize": 18
        },
        # expected/observed limit lines
        'expected.plot': {
            'marker': 'None',
            'linestyle': '--',
            'alpha': 1,
            'linewidth': 1
        },
        'observed.plot': {
            'marker': 'o',
            'alpha': 1,
            'linewidth': 1
        },
        # theory-prediction curve; the line and its optional error band are
        # self-contained (resolved without the base 'plot'/'fill_between'
        # entries) so they keep the rc-default line width and opaque fill
        'curve.plot': {
            'color': 'darkred'
        },
        'curve.fill_between': {
            'color': 'hh:darkpink'
        },
        # highlighted marker (e.g. the SM point)
        'highlight.plot': {
            'linewidth': 0,
            'marker': '*',
            'markersize': 20,
            'color': '#E9F1DF',
            'markeredgecolor': 'black'
        },
        # sigma-band fills. A band's target is '<dataset>.<key>' for a
        # dataset of dict-form data ('run2.1sigma') and the bare '<key>' for
        # single-frame data, so the base entry styles every band, a '<key>'
        # entry styles that band across datasets, and a '<dataset>.<key>'
        # entry one dataset's. Per-dataset distinctions (a hatch, a
        # transparency) are user-supplied under the dataset-scoped keys; the
        # class declares none, since the dataset names are the caller's.
        'fill_between': {
            'alpha': 1
        }
    }

    COLOR_MAP = {
        '2sigma': '#FDC536',
        '1sigma': '#4AD9D9',
        'expected': 'k',
        'observed': 'k'
    }

    LABEL_MAP = {
        '2sigma': r'Expected limit $\pm 2\sigma$',
        '1sigma': r'Expected limit $\pm 1\sigma$',
        'expected': 'Expected limit (95% CL)',
        'observed': 'Observed limit (95% CL)',
        # default labels for the curve / highlight artists, keyed by their
        # default registry names so `add_curve` / `add_highlight` resolve them
        # by name; overridable per-name through `label_map`
        'curve'    : 'Theory prediction',
        'highlight': 'SM prediction',
        # the allowed-interval annotation lines; the bounds and length are
        # raw floats, so the decimal precision is part of the template. The
        # template syntax is documented in docs/plotting/label-templates.md
        'expected_interval': r'Expected: %(xlabel)s$\in [%(lower_interval).2f, %(upper_interval).2f]$',
        'observed_interval': r'Observed: %(xlabel)s$\in [%(lower_interval).2f, %(upper_interval).2f]$',
        'expected_length': r'Allowed range: %(length).2f',
        'observed_length': r'Allowed range: %(length).2f'
    }

    CONFIG = {
        # box every filled legend entry (the sigma bands, a curve's error
        # band) with the 'legend_border' styles
        'polygon_legend_border': True,
        'theory_granularity': 1000,
        'interval_options': {
            'loc': (0.05, 0.25),
            'dy': 0.06,
            'use_signal_strength': True
        }
    }

    @property
    def theory_func(self) -> Optional[Callable]:
        return self._theory_func

    def __init__(self, data:Union[pd.DataFrame, dict[str, pd.DataFrame]],
                 theory_func:Callable=None,
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict[str, str]]=None,
                 column_map:Optional[dict]=None,
                 config:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 styles_map:Optional[dict]=None,
                 analysis_label_options:Optional[Union[dict, str]]='default',
                 template:Optional[Union[dict, str]]=None,
                 figure_index:Optional[int]=None,
                 verbosity:Union[int, str]='INFO'):
        """
        Parameters
        ----------
        data : pandas.DataFrame or dict of (str, pandas.DataFrame)
            Upper limit data, with the expected limit in column '0', the
            sigma bands in columns '-2', '-1', '1', '2', and the observed
            limit in column 'obs' (this default column layout is remapped
            through `column_map`). The scan-parameter values the curves are
            drawn against live in a column of the data (e.g. ``'mass'``),
            named per draw as ``draw(column)``. A single DataFrame
            holds one unnamed dataset, drawn under bare styling keys. A dict
            maps dataset names to DataFrames, overlaid on the same axis:
            each key becomes its dataset's styling domain
            (``'<dataset>.<key>'``) and ``draw(datasets=...)`` selects which
            datasets to draw, in which order.
        theory_func : callable, optional
            Theory prediction as a function of the scan parameter, used for
            the theory curve and for scaling limits to the prediction. It
            takes the scan values as a 1-D array and returns the prediction
            aligned with them (or a resampled ``(x, y)`` /
            ``(x, y, yerrlo, yerrhi)`` tuple); the accepted forms are
            documented in :meth:`set_theory_function`.
        color_map : dict, optional
            Overrides for the standard colors, keyed by '2sigma', '1sigma',
            'expected' and 'observed'. With dict-form data, a color is
            scoped to one dataset with ``'<dataset>.<key>'``
            (``{'run2.expected': 'r'}``); a key without a dataset-scoped
            entry falls back to the standard color, so datasets share the
            standard colors unless told apart explicitly.
        label_map : dict, optional
            Overrides for the standard legend labels. The standard keys are
            '2sigma', '1sigma', 'expected', 'observed', 'curve' (the theory
            curve) and 'highlight' (the highlighted marker). The curve and
            highlight labels are keyed by the artist's registry name, so
            ``add_curve(name=...)`` / ``add_highlight(name=...)`` resolve a
            label from ``label_map[name]``. With dict-form data, a label is
            scoped to one dataset with ``'<dataset>.<key>'``, e.g.
            ``{'run2.expected': 'Run 2 expected'}``; a key without a
            dataset-scoped entry falls back to the standard label.
        column_map : dict, optional
            Overrides for the data column each standard key is read from,
            keyed by the standard key. A band is given as a (lower, upper)
            pair of column names, a point as a single name (e.g.
            ``{'observed': 'obs_run2'}``). An entry left out keeps its default.
            See :attr:`UpperLimit2DPlot.COLUMN_MAP`.
        config : dict, optional
            Plot configuration overrides. The class defaults
            ``'polygon_legend_border'`` to True, boxing every filled legend
            entry with the ``'legend_border'`` styles. The class-specific
            options:

            - ``'theory_granularity'`` : int, default 1000
              Number of points the theory line is sampled at when
              intersecting it with a limit curve.
            - ``'interval_options'`` : dict
              Options of the allowed-range annotations drawn by
              ``draw(draw_interval=True)`` / ``draw(draw_length=True)``:
              ``'loc'`` is the axes-fraction position of the first
              annotation line and ``'dy'`` the vertical spacing between
              lines; with ``'use_signal_strength'`` (the default) the limit
              curve is intersected with the unit line on the
              signal-strength scale, while disabling it (together with
              ``scale_theory`` and a theory function) intersects the scaled
              limit with the theory prediction on the cross-section scale.
              A partial override keeps the remaining defaults, e.g.
              ``config={'interval_options': {'dy': 0.08}}``. The
              annotation texts are the ``'expected_interval'`` /
              ``'observed_interval'`` / ``'expected_length'`` /
              ``'observed_length'`` label-map entries, with the decimal
              precision part of the template
              (``'[%(lower_interval).2f, %(upper_interval).2f]'``).
        styles : dict or str, optional
            Global styles for plot elements. The sigma-band fills are styled
            through the ``'fill_between'`` entry, a band through
            ``'<key>.fill_between'`` (``'1sigma.fill_between'``), and, with
            dict-form data, one dataset's band through
            ``'<dataset>.<key>.fill_between'``
            (``'run2.1sigma.fill_between'`` — the place for a hatch or
            transparency that tells overlaid datasets apart). The expected
            and observed limit lines use the ``'expected.plot'`` /
            ``'observed.plot'`` entries, the theory curve the
            ``'curve.plot'`` / ``'curve.fill_between'`` entries, and the
            highlighted marker the ``'highlight.plot'`` entry. See
            :attr:`UpperLimit2DPlot.STYLES` for the defaults.
        styles_map : dict, optional
            Per-domain style overrides, merged over `styles`.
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
        # before the data is loaded, so the intake can read the column names
        self.column_map = mp.merge_classattr(type(self), 'COLUMN_MAP', copy=True)
        self.column_map &= column_map
        super().__init__(data=data,
                         color_map=color_map,
                         label_map=label_map,
                         config=config,
                         styles=styles,
                         styles_map=styles_map,
                         analysis_label_options=analysis_label_options,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)

        self.set_theory_function(theory_func)

    @staticmethod
    def parse_dataset(data:pd.DataFrame) -> pd.DataFrame:
        """Return a copy of `data`, so the drawn limits are unaffected by
        later edits to the caller's frame.

        The scan-parameter values live in a data column, named per draw
        (see :meth:`resolve_scan_values`), so the frame is stored as
        given."""
        return as_dataframe(data).copy()

    @staticmethod
    def resolve_scan_values(data:pd.DataFrame,
                            column:str) -> tuple[np.ndarray, pd.DataFrame]:
        """The scan-parameter values of a dataset, and the dataset ordered
        along them.

        The values are cast to float — string scan points would sort
        lexicographically ('10' before '9') and zigzag the curves — and the
        frame is sorted along them, the form the curves, bands and interval
        extraction read.

        Parameters
        ----------
        data : pandas.DataFrame
            One dataset.
        column : str
            The data column holding the scan-parameter values.

        Returns
        -------
        (numpy.ndarray, pandas.DataFrame)
            The sorted scan values, and the frame in that order. Data
            already in ascending order passes through without a copy; only
            an out-of-order frame is reindexed.
        """
        if column not in data.columns:
            raise ValueError(
                f'scan-parameter column {column!r} not found; available '
                f'columns: {list(data.columns)}'
            )
        values = data[column].to_numpy(dtype=float)
        if np.all(np.diff(values) >= 0):
            return values, data
        order = np.argsort(values, kind='stable')
        return values[order], data.iloc[order]


    def set_theory_function(self, func:Optional[Callable]=None,
                            offset_error:bool=False) -> None:
        """Set the theory prediction function.

        Parameters
        ----------
        func : Optional[Callable], default None
            A callable taking the scan-parameter values as a 1-D
            ``numpy.ndarray`` (it must be vectorized: the whole array is
            passed in one call) and returning one of:

            - the prediction as a scalar or an array aligned with the
              input — the common form;
            - an ``(x, y)`` pair — the curve resampled on its own grid;
            - an ``(x, y, yerrlo, yerrhi)`` 4-tuple — with an uncertainty
              band, the bounds read as absolute band-edge positions (see
              `offset_error`).

            The values drive ``draw(draw_theory_curve=True)`` and, with
            ``draw(scale_theory=True)``, multiply the limits — for the
            scaling, the returned values must align with the input array.
            ``None`` unsets the function.
        offset_error : bool, default False
            Interpret the 4-tuple's band entries as offsets below/above
            the curve instead of absolute band-edge positions.
        """
        if func is None:
            self._theory_func = None
            self._theory_offset_error = False
            return
        if not isinstance(func, Callable):
            raise TypeError('theory function must be callable')
        self._theory_func = func
        self._theory_offset_error = offset_error

    def get_theory_prediction(
        self, x:np.ndarray
    ) -> tuple[np.ndarray, Union[float, np.ndarray],
               Optional[np.ndarray], Optional[np.ndarray]]:
        if self.theory_func is None:
            raise RuntimeError('theory function not set')
        prediction = self.theory_func(x)
        if not isinstance(prediction, tuple):
            return np.array(x), prediction, None, None
        if len(prediction) == 2:
            return prediction[0], prediction[1], None, None
        elif len(prediction) == 4:
            return prediction[0], prediction[1], prediction[2], prediction[3]
        raise RuntimeError('invalid return format from theory function')

    def add_curve(self, x:np.ndarray, y:np.ndarray,
                  yerrlo:Optional[np.ndarray]=None,
                  yerrhi:Optional[np.ndarray]=None,
                  offset_error:bool=False,
                  label:Optional[str]=None,
                  name:str='curve',
                  line_styles:Optional[dict]=None,
                  fill_styles:Optional[dict]=None):
        """Add a curve (e.g. a theory prediction), optionally with a band.

        Parameters
        ----------
        x, y : np.ndarray
            The curve points.
        yerrlo, yerrhi : Optional[np.ndarray], default None
            The band's lower/upper bounds: absolute band-edge positions
            by default, or offsets below/above `y` when `offset_error`
            is True; omit both to draw a plain line.
        offset_error : bool, default False
            Interpret `yerrlo` / `yerrhi` as offsets from `y` instead of
            absolute positions.
        label : Optional[str], default None
            Legend label; defaults to ``label_map['<name>']``.
        name : str, default 'curve'
            The artist's registry name and styling domain. Styles
            resolve at draw time: the ``'curve.<artist>'`` kind
            defaults, then the ``'<name>.<artist>'`` entries, then
            `line_styles` / `fill_styles`; styles / label_map edits
            made before ``draw()`` take effect. Distinct names
            draw independent curves; re-using a name replaces it.
        line_styles : Optional[dict], default None
            Style overrides for the line (``ax.plot``).
        fill_styles : Optional[dict], default None
            Style overrides for the band (``ax.fill_between``).
        """
        # a no-band curve takes the band's fill color for its line
        if not name:
            raise ValueError('`name` must be a non-empty string.')
        styles_map = {}
        if line_styles is not None:
            styles_map['plot'] = combine_dict(line_styles)
        if fill_styles is not None:
            styles_map['fill_between'] = combine_dict(fill_styles)
        artist = ErrorBand(x=x, y=y, yerrlo=yerrlo, yerrhi=yerrhi,
                           offset_error=offset_error, label=label,
                           base_domain='curve', line_takes_fill_color=True,
                           styles_map=styles_map or None)
        self.add_artist(artist, name=name, overwrite=True)

    def add_highlight(self, x:float, y:float, label:Optional[str]=None,
                      name:str='highlight', styles:Optional[dict]=None):
        """Add a highlighted marker (e.g. the SM point).

        Parameters
        ----------
        x, y : float
            The marker position.
        label : Optional[str], default None
            Legend label; defaults to ``label_map['<name>']``.
        name : str, default 'highlight'
            The artist's registry name and styling domain. The marker
            resolves at draw time: the ``'highlight.plot'`` kind
            default (a star), then the ``'<name>.plot'`` entry, then
            `styles`. Styles / label_map edits made before ``draw()``
            therefore take effect. Distinct names draw independent
            markers; re-using a name replaces it.
        styles : Optional[dict], default None
            Style overrides for the marker (``ax.plot``).
        """
        if not name:
            raise ValueError('`name` must be a non-empty string.')
        override = combine_dict(styles) if styles is not None else None
        artist = Point(x=x, y=y, label=label, base_domain='highlight',
                       styles=override)
        self.add_artist(artist, name=name, overwrite=True)

    def draw_single_data(self, ax:Axes, data:pd.DataFrame,
                         column:str,
                         scale_theory:bool=False,
                         logx:bool=False,
                         logy:bool=False,
                         draw_expected:bool=True,
                         draw_observed:bool=True,
                         draw_errorband:bool=True,
                         target:Optional[str]=None) -> None:
        x, data = self.resolve_scan_values(data, column)

        if (not scale_theory) or (self.theory_func is None):
            scale_factor = 1.0
        else:
            _, scale_factor, _, _ = self.get_theory_prediction(x)

        handle_observed = handle_expected = handle_1sigma = handle_2sigma = None

        # draw +- 1, 2 sigma bands
        if draw_errorband:
            lo_1sigma, hi_1sigma = self.column_map['1sigma']
            lo_2sigma, hi_2sigma = self.column_map['2sigma']
            y_n1sigma = data[lo_1sigma].values * scale_factor
            y_n2sigma = data[lo_2sigma].values * scale_factor
            y_p1sigma = data[hi_1sigma].values * scale_factor
            y_p2sigma = data[hi_2sigma].values * scale_factor
            styles_2sigma = self.get_target_styles(
                'fill_between', self.color_map.format(target, '2sigma'))
            handle_2sigma = ax.fill_between(x, y_n2sigma, y_p2sigma, **styles_2sigma)
            styles_1sigma = self.get_target_styles(
                'fill_between', self.color_map.format(target, '1sigma'))
            handle_1sigma = ax.fill_between(x, y_n1sigma, y_p1sigma, **styles_1sigma)

        if (not logx) and (not logy):
            draw_fn = ax.plot
        elif logy and (not logx):
            draw_fn = ax.semilogy
        elif logx and (not logy):
            draw_fn = ax.semilogx
        else:
            draw_fn = ax.loglog

        if draw_observed:
            y_obs = data[self.column_map['observed']].values * scale_factor
            observed_styles = self.get_target_styles(
                'plot', self.color_map.format(target, 'observed'))
            handle_observed = draw_fn(x, y_obs, **observed_styles)[0]

        if draw_expected:
            y_exp = data[self.column_map['expected']].values  * scale_factor
            expected_styles = self.get_target_styles(
                'plot', self.color_map.format(target, 'expected'))
            handle_expected = draw_fn(x, y_exp, **expected_styles)[0]

        # register in the conventional legend order (observed, expected, then
        # the sigma bands) regardless of draw order, so the default insertion
        # order of the legend is the standard one
        handles_map = {}
        for key, handle in (('observed', handle_observed), ('expected', handle_expected),
                            ('1sigma', handle_1sigma), ('2sigma', handle_2sigma)):
            if handle is not None:
                handles_map[key] = handle
        self.update_legend_handles(handles_map, domain=target)

    def get_interval_options(self, option:Optional[dict]=None) -> dict:
        """The ``'interval_options'`` config entry with the per-call
        `option` overrides merged over it."""
        return combine_dict(self.get_target_config('interval_options'),
                            option)

    def get_interval_and_length(
        self, x:np.ndarray, y:np.ndarray, scale_theory:bool=False
    ) -> tuple[Optional[np.ndarray], Optional[float]]:
        theo_x = np.linspace(np.min(x), np.max(x), self.config['theory_granularity'])
        use_signal_strength = self.get_interval_options()['use_signal_strength']
        if (not use_signal_strength) and (scale_theory and (self.theory_func is not None)):
            _, scale_y, _, _ = self.get_theory_prediction(x)
            _, theo_y, _, _ = self.get_theory_prediction(theo_x)
            interval = get_intervals_between_curves(x, y * scale_y, theo_x, theo_y)
        else:
            interval = get_intervals_between_curves(x, y, theo_x, np.ones(theo_x.shape))
        if len(interval) == 0:
            return None, None
        if np.isfinite(interval).all():
            length = (interval[1] - interval[0])
        else:
            length = None
        return interval, length

    def draw_intervals(self, ax:Axes, data:pd.DataFrame,
                        column:str,
                        xlabel:Optional[str]=None,
                        scale_theory:bool=False,
                        draw_expected:bool=True,
                        draw_observed:bool=True,
                        draw_interval:bool=True,
                        draw_length:bool=True,
                        target:Optional[str]=None,
                        first_line:int=0,
                        option:Optional[dict]=None) -> int:
        """Annotate the allowed range(s) of the scan parameter.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to draw on.
        data : pandas.DataFrame
            The limit data the ranges are extracted from.
        column : str
            The data column holding the scan-parameter values.
        xlabel : str, optional
            The scan parameter's label, filled into the annotation text.
        scale_theory : bool, default False
            Multiply the limits by the theory function's scale factor.
        draw_expected, draw_observed : bool, default True
            Which limit curves to annotate.
        draw_interval, draw_length : bool, default True
            Whether to annotate the allowed range and its total length.
        target : str, optional
            The dataset the annotation belongs to; scopes the label
            lookups, so a per-dataset text is an ordinary
            ``'<dataset>.expected_interval'`` label-map entry.
        first_line : int, default 0
            The stacking index the first annotation line takes; lets a
            multi-dataset draw continue one text block instead of
            overprinting it.
        option : dict, optional
            Per-call overrides of the ``'interval_options'`` config entry.

        Returns
        -------
        int
            The number of annotation lines drawn.
        """
        # an absent axis label leaves the annotation text without a
        # variable name rather than printing a literal 'None'
        if xlabel is None:
            xlabel = ''
        option = self.get_interval_options(option)
        loc = option['loc']
        dy  = option['dy']
        texts = []
        x, data = self.resolve_scan_values(data, column)
        for flag, key in [(draw_expected, 'expected'),
                          (draw_observed, 'observed')]:
            if not flag:
                continue
            y = data[self.column_map[key]].values
            interval, length = self.get_interval_and_length(x, y, scale_theory=scale_theory)
            if draw_interval and (interval is not None):
                # the bounds are raw floats: the decimal precision is part
                # of the label template; an unbounded edge formats as inf
                # and renders as N.A.
                interval_str = self.get_target_label(
                    f'{key}_interval', target,
                    values={'xlabel': xlabel,
                            'lower_interval': interval[0],
                            'upper_interval': interval[1]})
                interval_str = interval_str.replace('-inf', r'N.A.').replace('inf', 'N.A.')
                texts.append(interval_str)
            if draw_length and (length is not None):
                texts.append(self.get_target_label(
                    f'{key}_length', target, values={'length': length}))
        annotate_styles = self.get_target_styles('annotate', target)
        annotate_styles.setdefault('xycoords', 'axes fraction')
        for i, text in enumerate(texts, start=first_line):
            ax.annotate(text, (loc[0], loc[1] - i * dy), **annotate_styles)
        return len(texts)

    def draw(self, column:str,
             xlabel:Optional[str]=None, ylabel:Optional[str]=None,
             ylim:Optional[tuple[float, float]]=None,
             xlim:Optional[tuple[float, float]]=None,
             datasets:Optional[list[str]]=None,
             scale_theory:Union[bool, dict]=False, logx:bool=False,
             logy:bool=False,
             draw_expected:Union[bool, dict]=True,
             draw_observed:Union[bool, dict]=True,
             draw_errorband:Union[bool, dict]=True,
             draw_theory_curve:bool=False, draw_interval:bool=False,
             draw_length:bool=False,
             legend_order:Optional[list[str]]=None) -> Axes:
        """Draw the limit-vs-scan-parameter plot.

        Parameters
        ----------
        column : str
            The data column holding the scan-parameter values the curves
            are drawn against (e.g. ``'mass'``).
        xlabel, ylabel : str, optional
            Axis labels; ``None`` (the default) draws none.
        ylim, xlim : Optional[tuple], default None
            Axis ranges.
        datasets : list[str], optional
            The datasets to draw, in order (the first paints underneath).
            Single-frame data holds one unnamed dataset: leave this as
            ``None`` (the default) and the frame draws under bare keys.
            Dict-form data requires the selection: name the dict keys to
            draw, e.g. ``datasets=['nominal', 'run2']``; each drawn dataset
            takes its key as its styling domain. A name that is not a dict
            key raises.
        scale_theory : bool or dict, default False
            Multiply the limits by the theory function's scale factor. A
            plain value applies to every drawn dataset; a dict keyed by
            dataset name applies per dataset.
        logx, logy : bool, default False
            Use a logarithmic axis.
        draw_expected : bool or dict, default True
            Draw the expected-limit line. A plain value applies to every
            drawn dataset; a dict keyed by dataset name applies per dataset
            (``draw_expected={'run2': False}``; a dataset the dict does not
            name keeps the default).
        draw_observed : bool or dict, default True
            Draw the observed-limit line; plain value or per-dataset dict.
        draw_errorband : bool or dict, default True
            Draw the 1/2 sigma bands; plain value or per-dataset dict.
        draw_theory_curve : bool, default False
            Add the theory prediction as a 'curve' artist spanning the
            drawn datasets' scan range (requires the theory function;
            skipped when a 'curve' artist is already registered).
        draw_interval : bool, default False
            Annotate the allowed interval(s) of the scan parameter, one
            block stacking every drawn dataset's lines.
        draw_length : bool, default False
            Annotate the total allowed length of the scan parameter.
        legend_order : Optional[list], default None
            Legend entry names, taken verbatim (unknown names are
            skipped); defaults to the handle registration order. With
            dict-form data the entries are dataset-scoped
            (``'<dataset>.<key>'``).

        Returns
        -------
        Axes
        """
        # validate before the frame exists, so a refused call opens no figure
        drawn = self.resolve_datasets(datasets)
        self._check_dataset_options(drawn,
                                    scale_theory=scale_theory,
                                    draw_expected=draw_expected,
                                    draw_observed=draw_observed,
                                    draw_errorband=draw_errorband)

        ax = self.draw_frame()

        dataset_options = {}
        for name in drawn:
            dataset_options[name] = {
                'data': self.get_dataset(name, copy=False),
                'scale_theory': self._per_dataset(scale_theory, name, default=False),
                'draw_expected': self._per_dataset(draw_expected, name, default=True),
                'draw_observed': self._per_dataset(draw_observed, name, default=True),
                'draw_errorband': self._per_dataset(draw_errorband, name, default=True),
            }

        for name, options in dataset_options.items():
            self.draw_single_data(ax, options['data'], column=column,
                                  logx=logx, logy=logy,
                                  scale_theory=options['scale_theory'],
                                  draw_expected=options['draw_expected'],
                                  draw_observed=options['draw_observed'],
                                  draw_errorband=options['draw_errorband'],
                                  target=name)

        if draw_theory_curve and (self.theory_func is not None) and ('curve' not in self._artists):
            # the curve spans the drawn datasets' scan range
            spans = [self.resolve_scan_values(options['data'], column)[0]
                     for options in dataset_options.values()]
            xmin = min(span.min() for span in spans)
            xmax = max(span.max() for span in spans)
            theo_x = np.linspace(xmin, xmax, self.config['theory_granularity'] + 1)
            theo_x, theo_y, theo_yerrlo, theo_yerrhi = self.get_theory_prediction(theo_x)
            self.add_curve(theo_x, theo_y, theo_yerrlo, theo_yerrhi,
                           offset_error=self._theory_offset_error)

        # the curve, highlight and any other registered artists are drawn
        # and legend-registered centrally
        self.draw_artists(ax)

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel,
                                  ylim=ylim, xlim=xlim)

        if draw_interval or draw_length:
            # one text block: each dataset's lines continue below the last
            first_line = 0
            for name, options in dataset_options.items():
                first_line += self.draw_intervals(
                    ax, options['data'], column=column, xlabel=xlabel,
                    scale_theory=options['scale_theory'],
                    draw_expected=options['draw_expected'],
                    draw_observed=options['draw_observed'],
                    draw_interval=draw_interval,
                    draw_length=draw_length,
                    target=name,
                    first_line=first_line)

        # legend entries default to their insertion order (the order handles
        # were registered: observed, expected, sigma bands, then curves /
        # highlights); a caller overrides it verbatim through `legend_order`.
        # The registered handle keys are already dataset-scoped, so no per-domain
        # expansion is needed here.
        if legend_order is not None:
            self.legend_order = list(legend_order)
        else:
            self.legend_order = list(self.handles)

        self.draw_legend(ax, targets=self.legend_order)

        return ax
