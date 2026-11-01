from typing import Optional, Union
from collections.abc import Callable

import numpy as np
import pandas as pd

from matplotlib.axes import Axes

from quickstats import mappings as mp
from quickstats.core.scopes import scope_applies_to
from quickstats.concepts import Graph1D
from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat, as_dataframe
from quickstats.plots.artists import ErrorBand, Point
from quickstats.plots.limit_schema import DEFAULT_LIMIT_COLUMN_MAP
from quickstats.utils.common_utils import combine_dict
from quickstats.maths.interpolation import get_intervals_between_curves

class UpperLimit2DPlot(AbstractPlot):
    r"""
    Plot upper limits as a function of a scan parameter — in the
    typical use case, the 95% CL limit on a signal cross section over a
    resonance mass or a coupling.

    The observed limit is drawn against the expected limit and its one-
    and two-sigma bands. A theory prediction can be overlaid as a curve
    and the excluded range of the scan parameter annotated. Up to three
    scans can be overlaid for comparison, each in its own color.

    Examples
    --------
    A limit scan over a mass column, in the column layout quickstats
    writes ('0' the expected limit, '-2'/'-1'/'1'/'2' the band edges,
    'obs' the observed limit)::

        x = np.linspace(1, 5, 9)
        df = pd.DataFrame({'mass': x, '-2': x - 2, '-1': x - 1,
                           '0': x, '1': x + 1, '2': x + 2,
                           'obs': x + 0.5})
        UpperLimit2DPlot(df).draw(
            'mass', xlabel=r'$m_X$ [GeV]',
            ylabel=r'95% CL upper limit on $\sigma$ [pb]')

    The theory prediction overlaid as a curve, with the allowed range
    of the scan parameter annotated::

        plot = UpperLimit2DPlot(df, theory_func=lambda m: 2.0 / m)
        plot.draw('mass', xlabel=r'$m_X$ [GeV]',
                  draw_theory_curve=True, draw_interval=True)

    Two limit scans overlaid for comparison. The first keeps the bands
    and the second is drawn as lines, in its own color and marker::

        df2 = df.assign(obs=df['obs'] * 1.2)
        UpperLimit2DPlot({'nominal': df, 'run2': df2}).draw(
            'mass', datasets=['nominal', 'run2'])

    The same comparison with the second scan recolored and given its
    bands as well::

        UpperLimit2DPlot(
            {'nominal': df, 'run2': df2},
            color_map={'run2.expected': 'crimson',
                       'run2.observed': 'crimson'},
        ).draw('mass', datasets=['nominal', 'run2'],
               draw_errorband=True)

    The constructor options are documented on :meth:`__init__`.
    """

    # names the class already uses for the things it draws: a dataset,
    # curve or highlight of one of these names would take that object's
    # colors, labels and styles. 'curve' and 'highlight' are absent because
    # they are the default names of the artists add_curve and add_highlight
    # create, which reserving them would refuse.
    RESERVED_NAMES = frozenset({
        'expected', 'observed', '1sigma', '2sigma',
        # the positional domains ('dataset_2.expected', ...) name a
        # dataset by its drawing position, so a dataset of that shape would
        # take the colors of whichever dataset draws there
        r'dataset_\d+',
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
        # sigma-band fills: this entry styles every band, a '<key>' entry
        # styles that band across datasets, and a '<dataset>.<key>' entry
        # one dataset's
        'fill_between': {
            'alpha': 1
        },
        # each position past the first draws its observed limit with its
        # own marker, and the third its expected limit with its own dashes,
        # so a comparison is not read from color alone
        'dataset_2.observed.plot': {
            'marker': 's'
        },
        'dataset_3.observed.plot': {
            'marker': '^'
        },
        'dataset_3.expected.plot': {
            'linestyle': '-.'
        },
        # the bands belong to the first dataset by default; a caller who
        # asks for a later dataset's gets them outlined and hatched
        # underneath
        'dataset_2.1sigma.fill_between': {
            'edgecolor': '#5790FC',
            'linewidth': 0.8,
            'hatch': '///',
            'zorder': 0.9
        },
        'dataset_2.2sigma.fill_between': {
            'edgecolor': '#5790FC',
            'linewidth': 0.8,
            'hatch': '///',
            'zorder': 0.9
        },
        'dataset_3.1sigma.fill_between': {
            'edgecolor': '#7A21DD',
            'linewidth': 0.8,
            'hatch': '\\\\\\',
            'zorder': 0.8
        },
        'dataset_3.2sigma.fill_between': {
            'edgecolor': '#7A21DD',
            'linewidth': 0.8,
            'hatch': '\\\\\\',
            'zorder': 0.8
        }
    }

    COLOR_MAP = {
        '2sigma': '#FDC536',
        '1sigma': '#4AD9D9',
        'expected': 'k',
        'observed': 'k',
        # overlaid datasets are told apart by drawing position: the second
        # takes the 'dataset_2' colors, the third 'dataset_3'. A dataset
        # resolves against its own name first, then its position, then the
        # bare key, so the first position is left to the keys above and an
        # override of one still reaches it. Each position's band colors are
        # its line color over white and apply only when its bands are
        # drawn. A dataset past the last position warns.
        'dataset_2.2sigma': '#D5E3FE',
        'dataset_2.1sigma': '#ABC8FE',
        'dataset_2.expected': '#5790FC',
        'dataset_2.observed': '#5790FC',
        'dataset_3.2sigma': '#DEC8F6',
        'dataset_3.1sigma': '#BC90EE',
        'dataset_3.expected': '#7A21DD',
        'dataset_3.observed': '#7A21DD',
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
            holds one unnamed dataset. A dict maps dataset names to
            DataFrames, overlaid on the same axis: the color, label and
            style options below apply to a single dataset when prefixed
            with its name (``'<dataset>.<key>'``, e.g.
            ``'run2.expected'``), and ``draw(datasets=...)`` selects
            which datasets to draw, in which order.
        theory_func : callable, optional
            Theory prediction as a function of the scan parameter, used for
            the theory curve and for scaling limits to the prediction. It
            takes the scan values as a 1-D array and returns the prediction
            aligned with them (or a resampled ``(x, y)`` /
            ``(x, y, yerrlo, yerrhi)`` tuple); the accepted forms are
            documented in :meth:`set_theory_function`.
        color_map : dict, optional
            Color overrides. A key takes one of two forms: ``<key>``
            colors that object everywhere ('2sigma', '1sigma',
            'expected', 'observed'), and ``<dataset>.<key>`` colors it
            for one dataset only, by its name
            (``{'run2.expected': 'r'}``) or by the order it is drawn in
            — ``{'dataset_2.expected': 'r'}`` colors whichever dataset
            is drawn second, which is how overlaid datasets are told
            apart by default. When two entries apply to the same object,
            the two-part key overrides the bare one, and a dataset's
            name overrides its position in the drawing order. In a
            comparison a bare key reaches the first dataset; name the
            dataset or the position to color the others.
        label_map : dict, optional
            Display label overrides. ``<key>`` relabels an object's
            legend entry ('2sigma', '1sigma', 'expected', 'observed',
            'curve' for the theory curve, 'highlight' for the
            highlighted marker); ``<dataset>.<key>`` relabels it for one
            dataset only and overrides the bare form
            (``{'run2.expected': 'Run 2 expected'}``, shown through an
            explicit ``legend_order``). A curve or marker added under a
            custom name (``add_curve(name=...)`` /
            ``add_highlight(name=...)``) takes its label from the entry
            of that name instead.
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
            (``'run2.1sigma.fill_between'``). The expected and observed
            limit lines use the ``'expected.plot'`` / ``'observed.plot'``
            entries, the theory curve the ``'curve.plot'`` /
            ``'curve.fill_between'`` entries, and the highlighted marker
            the ``'highlight.plot'`` entry. A drawing position in place of
            the dataset name (``'dataset_2.observed.plot'``) styles
            whichever dataset is drawn there, which is how overlaid
            datasets take their markers and dashes by default. See
            :attr:`UpperLimit2DPlot.STYLES` for the defaults.
        styles_map : dict, optional
            Style overrides grouped by the object they apply to, e.g.
            ``{'1sigma': {'fill_between': {'hatch': '//'}}}``; merged
            over `styles`.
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
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)

        self.set_theory_function(theory_func)

    @staticmethod
    def parse_dataset(data:pd.DataFrame) -> pd.DataFrame:
        """Return a copy of `data`, so the drawn limits are unaffected by
        later edits to the caller's frame."""
        return as_dataframe(data).copy()

    @staticmethod
    def resolve_scan_values(data:pd.DataFrame,
                            column:str) -> tuple[np.ndarray, pd.DataFrame]:
        """The scan-parameter values of a dataset, and the dataset ordered
        along them.

        The values are cast to float and the frame is sorted along them. A
        value that is not a number raises, naming the column and the value.

        Parameters
        ----------
        data : pandas.DataFrame
            One dataset.
        column : str
            The data column holding the scan-parameter values.

        Returns
        -------
        (numpy.ndarray, pandas.DataFrame)
            The sorted scan values, and the frame in that order. A frame
            already in ascending order is returned uncopied.
        """
        if column not in data.columns:
            raise ValueError(
                f'scan-parameter column {column!r} not found; available '
                f'columns: {list(data.columns)}'
            )
        try:
            values = data[column].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            invalid = []
            for value in data[column]:
                try:
                    float(value)
                except (TypeError, ValueError):
                    if value not in invalid:
                        invalid.append(value)
            if not invalid:
                raise
            raise ValueError(
                f'scan-parameter column {column!r} must hold numbers, but '
                f'holds the non-numeric value(s): {invalid}'
            ) from exc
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
            The name the curve is styled and labeled under. A
            ``'<name>.plot'`` / ``'<name>.fill_between'`` styles entry
            or a ``label_map['<name>']`` label applies to it on top of
            the ``'curve.plot'`` / ``'curve.fill_between'`` defaults
            (then `line_styles` / `fill_styles`), even when set after
            this call, since the curve's styles are read when it is
            drawn. Distinct names draw independent curves; re-using a
            name replaces the curve.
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
        if offset_error:
            graph = Graph1D(x, y, yerr=None if yerrlo is None and yerrhi is None else (yerrlo, yerrhi))
        else:
            graph = Graph1D.from_bounds(x, y, ylow=yerrlo, yhigh=yerrhi)
        artist = ErrorBand(graph=graph, label=label, base_domain='curve',
                           line_takes_fill_color=True, styles_map=styles_map or None)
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
            The name the marker is styled and labeled under. A
            ``'<name>.plot'`` styles entry or a ``label_map['<name>']``
            label applies to it on top of the ``'highlight.plot'``
            default (a star) and `styles`, even when set after this
            call, since the marker's styles are read when it is drawn.
            Distinct names draw independent markers; re-using a name
            replaces the marker.
        styles : Optional[dict], default None
            Style overrides for the marker (``ax.plot``).
        """
        if not name:
            raise ValueError('`name` must be a non-empty string.')
        override = combine_dict(styles) if styles is not None else None
        artist = Point(x=x, y=y, label=label, base_domain='highlight',
                       styles=override)
        self.add_artist(artist, name=name, overwrite=True)

    def _color_scoped(self, key:str, domain:Optional[str]) -> bool:
        """Whether an entry scoped to `domain` colors `key`.

        Follows the :meth:`get_target_color` cascade: the first
        value-bearing scope decides, and an entry that also addresses the
        bare key does not count as scoped."""
        if domain is None:
            return False
        for scope, _ in self.color_map.iter_resolved_items(
            domain,
            domain_suffix=key,
        ):
            return not scope_applies_to(
                scope,
                key,
                separator=self.color_map.separator,
            )
        return False

    def draw_single_data(self, ax:Axes, data:pd.DataFrame,
                         column:str,
                         scale_theory:bool=False,
                         logx:bool=False,
                         logy:bool=False,
                         draw_expected:bool=True,
                         draw_observed:bool=True,
                         draw_errorband:bool=True,
                         target:Optional[str]=None,
                         index:int=0) -> None:
        x, data = self.resolve_scan_values(data, column)

        position = self.POSITION_DOMAIN_FMT.format(index=index + 1)

        def with_position(artist:str, key:str) -> dict:
            """The artist's styles, resolved for the dataset at its position.

            The dataset is the primary domain and its drawing position is an
            alias, so an entry naming the dataset outranks the position's,
            which in turn outranks the bare key.
            """
            primary_target = self.color_map.join(target or position, key)
            aliases = (
                (self.color_map.join(position, key),)
                if target is not None else ()
            )
            return self.get_target_styles(
                artist,
                primary_target,
                aliases=aliases,
            )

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
            styles_2sigma = with_position('fill_between', '2sigma')
            handle_2sigma = ax.fill_between(x, y_n2sigma, y_p2sigma, **styles_2sigma)
            styles_1sigma = with_position('fill_between', '1sigma')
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
            observed_styles = with_position('plot', 'observed')
            handle_observed = draw_fn(x, y_obs, **observed_styles)[0]

        if draw_expected:
            y_exp = data[self.column_map['expected']].values  * scale_factor
            expected_styles = with_position('plot', 'expected')
            handle_expected = draw_fn(x, y_exp, **expected_styles)[0]

        # register in the conventional legend order (observed, expected, then
        # the sigma bands) regardless of draw order, so the default insertion
        # order of the legend is the standard one
        handles_map = {}
        for key, handle in (('observed', handle_observed), ('expected', handle_expected),
                            ('1sigma', handle_1sigma), ('2sigma', handle_2sigma)):
            if handle is not None:
                handles_map[key] = handle
        # the first dataset drawn also provides the global (bare-key)
        # handles, so a comparison's default legend shows each entry once
        self.update_legend_handles(handles_map, domain=target, globalize=True)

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
             title:Optional[str]=None,
             ylim:Optional[tuple[float, float]]=None,
             xlim:Optional[tuple[float, float]]=None,
             datasets:Optional[list[str]]=None,
             scale_theory:Union[bool, dict]=False, logx:bool=False,
             logy:bool=False,
             draw_expected:Union[bool, dict]=True,
             draw_observed:Union[bool, dict]=True,
             draw_errorband:Union[bool, dict, None]=None,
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
        title : str, optional
            Title of the plot, drawn with the ``title`` styles entry.
        ylim, xlim : Optional[tuple], default None
            Axis ranges.
        datasets : list[str], optional
            The datasets to draw, in order (the first paints underneath).
            Single-frame data holds one unnamed dataset: leave this as
            ``None`` (the default). Dict-form data requires the
            selection: name the dict keys to draw, e.g.
            ``datasets=['nominal', 'run2']``; a color, label or style
            entry prefixed with a dataset name (``'run2.expected'``)
            then applies to that dataset alone. A name that is not a
            dict key raises.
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
        draw_errorband : bool or dict, optional
            Draw the 1/2 sigma bands. Left unset, a dataset drawn alone
            gets its bands and a comparison gives them to the first
            dataset only, the rest being read from their lines. Set it to
            draw them anyway (``True``, or per dataset as
            ``{'run2': True}``); the further datasets' bands then come out
            outlined and hatched underneath the first's.
        draw_theory_curve : bool, default False
            Draw the theory prediction as a curve spanning the drawn
            datasets' scan range (requires the theory function; skipped
            when :meth:`add_curve` already added a curve under the
            default name).
        draw_interval : bool, default False
            Annotate the allowed interval(s) of the scan parameter, one
            block stacking every drawn dataset's lines.
        draw_length : bool, default False
            Annotate the total allowed length of the scan parameter.
        legend_order : Optional[list], default None
            Legend entry names, taken verbatim (unknown names are
            skipped); defaults to the handle registration order, which
            reads observed, expected, then the bands whatever order they
            were drawn in.
            With dict-form data the entries carry the dataset name
            (``'<dataset>.<key>'``, e.g. ``'run2.expected'``).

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

        # a dataset drawn alone keeps the standard colors; only a comparison
        # gives its datasets the colors of their drawing positions, and gives
        # the bands to the first of them alone
        comparison = len(drawn) > 1
        # a position the class has no colors for would repeat the first
        # dataset's, which the positions exist to prevent
        unmapped_positions: list[str] = []
        dataset_options = {}
        for index, name in enumerate(drawn):
            band_default = (index == 0) if comparison else True
            if comparison and index:
                position = self.POSITION_DOMAIN_FMT.format(index=index + 1)
                if any(not self._color_scoped(key, name)
                       and not self._color_scoped(key, position)
                       for key in ('expected', 'observed')):
                    unmapped_positions.append(position)
            dataset_options[name] = {
                'data': self.get_dataset(name, copy=False),
                'scale_theory': self._per_dataset(scale_theory, name, default=False),
                'draw_expected': self._per_dataset(draw_expected, name, default=True),
                'draw_observed': self._per_dataset(draw_observed, name, default=True),
                'draw_errorband': (band_default if draw_errorband is None else
                                   self._per_dataset(draw_errorband, name,
                                                     default=band_default)),
            }

        for index, (name, options) in enumerate(dataset_options.items()):
            self.draw_single_data(ax, options['data'], column=column,
                                  index=index,
                                  logx=logx, logy=logy,
                                  scale_theory=options['scale_theory'],
                                  draw_expected=options['draw_expected'],
                                  draw_observed=options['draw_observed'],
                                  draw_errorband=options['draw_errorband'],
                                  target=name)

        if unmapped_positions:
            wanted = ', '.join(
                f"'{position}.expected' / '{position}.observed'"
                for position in unmapped_positions)
            self.stdout.warning(
                f'No color entries for {wanted}, so these datasets repeat '
                'the colors of the first; add the entries to color_map to '
                'tell them apart.'
            )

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
        self.finalize()

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel, title=title,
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

        # the default legend shows each standard entry once, through the
        # global handles the first drawn dataset provides, with curves and
        # highlights trailing; a caller overrides it verbatim through
        # `legend_order`, where the dataset-scoped entries ('run2.expected')
        # remain addressable
        if legend_order is not None:
            self.legend_order = list(legend_order)

        self.draw_legend(ax, targets=self.legend_order or None)

        return ax
