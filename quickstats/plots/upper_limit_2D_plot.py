from typing import Optional, Union
from collections.abc import Callable

import numpy as np
import pandas as pd

import matplotlib.patches as patches

from quickstats import mappings as mp
from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat, as_dataframe
from quickstats.plots.artists import ErrorBand, Point
from quickstats.plots.limit_schema import DEFAULT_LIMIT_COLUMN_MAP
from quickstats.utils.common_utils import combine_dict
from quickstats.maths.interpolation import get_intervals_between_curves

class UpperLimit2DPlot(AbstractPlot):

    # the domains of the two datasets, used when both are drawn. A single
    # dataset is drawn un-scoped, so its targets are the bare keys ('1sigma')
    # and a styles/color/label entry written for it keeps working, through the
    # suffix cascade, once a secondary dataset is added.
    PRIMARY_DOMAIN = 'primary'
    SECONDARY_DOMAIN = 'secondary'

    # the words the class leads a styles or colour key with, and does not
    # itself use as an artist name. A curve or highlight named through
    # add_curve / add_highlight takes that name as its styling domain, so a
    # name spelling a limit line would take the line's styles and label.
    # 'primary' and 'secondary' lead only a two-part scope, which no artist
    # name can spell, but they are reserved as class vocabulary anyway.
    #
    # 'curve' and 'highlight' are absent deliberately: each is both an artist
    # kind, leading '<kind>.plot', and the default name of the artist of that
    # kind, which is how its label resolves. Reserving either would reject the
    # class's own default.
    RESERVED_NAMES = frozenset({
        'expected', 'observed', 'primary', 'secondary',
    })

    DATA_FORMAT = DataFormat.SINGLE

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
        # sigma-band fills. A band's target is '<dataset>.<key>' when two
        # datasets are drawn ('primary.1sigma') and the bare '<key>' when one
        # is ('1sigma'), so the base entry styles every band, a '<key>' entry
        # styles that band in both cases, and a '<dataset>.<key>' entry styles
        # it only in the two-dataset case. The hatch and transparency that
        # tell the two datasets apart therefore live under the dataset-scoped
        # keys, and reach an artist only when both datasets are drawn.
        'fill_between': {
            'alpha': 1
        },
        'primary.1sigma.fill_between': {
            'hatch': '\\\\\\',
            'alpha': 0.9
        },
        'primary.2sigma.fill_between': {
            'hatch': '\\\\\\',
            'alpha': 0.9
        },
        'secondary.1sigma.fill_between': {
            'hatch': '///',
            'alpha': 0.8
        },
        'secondary.2sigma.fill_between': {
            'hatch': '///',
            'alpha': 0.8
        }
    }

    COLOR_MAP = {
        '2sigma': '#FDC536',
        '1sigma': '#4AD9D9',
        'expected': 'k',
        'observed': 'k',
        # secondary-dataset overrides; keys not listed fall back to the
        # standard colors
        'secondary.expected': 'r',
        'secondary.observed': 'r'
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
        'theory_granularity': 1000,
        'constraint_options': {
            'loc': (0.05, 0.25),
            'dy': 0.06,
            'use_signal_strength': True
        }
    }

    @property
    def theory_func(self):
        return self._theory_func

    def __init__(self, data:pd.DataFrame,
                 additional_data:Optional[list[dict]]=None,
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
        data : pandas.DataFrame
            Upper limit data indexed by the scan parameter, with the expected
            limit in column '0', the sigma bands in columns '-2', '-1', '1',
            '2', and the observed limit in column 'obs'. This default column
            layout is remapped through `column_map`.
        additional_data : list of dict, optional
            The secondary limit dataset, overlaid on the same axis, as a
            single-entry list holding the keyword arguments of
            :meth:`add_data`. At most one may be given.
        theory_func : callable, optional
            Theory prediction as a function of the scan parameter, used for
            the theory curve and for scaling limits to the prediction.
        color_map : dict, optional
            Overrides for the standard colors, keyed by '2sigma', '1sigma',
            'expected' and 'observed'. When two datasets are drawn, a color
            is scoped to one of them with ``'primary.<key>'`` /
            ``'secondary.<key>'``; a key without a domain-scoped entry falls
            back to the standard color.
        label_map : dict, optional
            Overrides for the standard legend labels. The standard keys are
            '2sigma', '1sigma', 'expected', 'observed', 'curve' (the theory
            curve) and 'highlight' (the highlighted marker). The curve and
            highlight labels are keyed by the artist's registry name, so
            ``add_curve(name=...)`` / ``add_highlight(name=...)`` resolve a
            label from ``label_map[name]``. When two datasets are drawn, a
            label is scoped to one of them with ``'primary.<key>'`` /
            ``'secondary.<key>'``, e.g.
            ``{'secondary.expected': 'Run 2 expected'}``. A key without a
            domain-scoped entry falls back to the standard label.
        column_map : dict, optional
            Overrides for the data column each standard key is read from,
            keyed by the standard key. A band is given as a (lower, upper)
            pair of column names, a point as a single name (e.g.
            ``{'observed': 'obs_run2'}``). An entry left out keeps its default.
            See :attr:`UpperLimit2DPlot.COLUMN_MAP`.
        config : dict, optional
            Plot configuration overrides. The class-specific options:

            - ``'theory_granularity'`` : int, default 1000
              Number of points the theory line is sampled at when
              intersecting it with a limit curve.
            - ``'constraint_options'`` : dict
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
              ``config={'constraint_options': {'dy': 0.08}}``. The
              annotation texts are the ``'expected_interval'`` /
              ``'observed_interval'`` / ``'expected_length'`` /
              ``'observed_length'`` label-map entries, with the decimal
              precision part of the template
              (``'[%(lower_interval).2f, %(upper_interval).2f]'``).
        styles : dict or str, optional
            Global styles for plot elements. The sigma-band fills are styled
            through the ``'fill_between'`` entry, a band of one dataset
            through ``'<key>.fill_between'`` (``'1sigma.fill_between'``), and,
            when two datasets are drawn, a band of one of them through
            ``'<domain>.<key>.fill_between'``
            (``'secondary.2sigma.fill_between'``). The hatch and transparency
            that tell the two datasets apart are the class defaults of those
            dataset-scoped entries, so they reach an artist only when both
            datasets are drawn, and are dropped by overriding the same entry
            (``{'primary.1sigma.fill_between': {'hatch': None}}``). The
            expected and observed limit lines use the ``'expected.plot'`` /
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

        self.additional_data = []
        if additional_data is not None:
            for _data in additional_data:
                self.add_data(**_data)

        self.set_theory_function(theory_func)

    @staticmethod
    def parse_dataset(data:pd.DataFrame) -> pd.DataFrame:
        """Return a copy of `data` indexed by float and sorted along it, the
        form the limit curves and bands are read in."""
        data = as_dataframe(data).copy()
        data.index = data.index.astype(float)
        data = data.sort_index()
        return data

    def set_theory_function(self, func:Optional[Callable]=None,
                            offset_error:bool=False):
        """Set the theory prediction function.

        Parameters
        ----------
        func : Optional[Callable], default None
            A callable ``f(x)`` returning a scale factor (scalar or
            array), an ``(x, y)`` pair, or an ``(x, y, yerrlo, yerrhi)``
            4-tuple. Drives ``draw(draw_theory_curve=True)`` and
            ``draw(scale_theory=True)``. ``None`` unsets the function.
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

    def get_theory_prediction(self, x:np.ndarray):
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

    def draw_single_data(self, ax, data:pd.DataFrame,
                         column:Optional[str]=None,
                         scale_theory:bool=False,
                         logx:bool=False,
                         logy:bool=False,
                         draw_expected:bool=True,
                         draw_observed:bool=True,
                         draw_errorband:bool=True,
                         domain:Optional[str]=None):
        if column is None:
            x = data.index.astype(float).values
        else:
            x = data[column].values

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
                'fill_between', self.color_map.format(domain, '2sigma'))
            handle_2sigma = ax.fill_between(x, y_n2sigma, y_p2sigma, **styles_2sigma)
            styles_1sigma = self.get_target_styles(
                'fill_between', self.color_map.format(domain, '1sigma'))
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
                'plot', self.color_map.format(domain, 'observed'))
            handle_observed = draw_fn(x, y_obs, **observed_styles)[0]

        if draw_expected:
            y_exp = data[self.column_map['expected']].values  * scale_factor
            expected_styles = self.get_target_styles(
                'plot', self.color_map.format(domain, 'expected'))
            handle_expected = draw_fn(x, y_exp, **expected_styles)[0]

        # register in the conventional legend order (observed, expected, then
        # the sigma bands) regardless of draw order, so the default insertion
        # order of the legend is the standard one
        handles_map = {}
        for key, handle in (('observed', handle_observed), ('expected', handle_expected),
                            ('1sigma', handle_1sigma), ('2sigma', handle_2sigma)):
            if handle is not None:
                handles_map[key] = handle
        self.update_legend_handles(handles_map, domain=domain)

    def add_data(self, data:pd.DataFrame, colors:Optional[dict]=None,
                 labels:Optional[dict]=None, draw_expected:bool=True,
                 draw_observed:bool=False,
                 draw_errorband:bool=False):
        """
        Add the secondary limit dataset, overlaid on the same axis.

        At most one may be added: two sets of sigma bands are already dense,
        and a third is unreadable.

        Parameters
        ----------
        data : pandas.DataFrame
            Limit data in the same format as the primary data.
        colors : dict, optional
            Color overrides for this dataset, keyed by '2sigma', '1sigma',
            'expected' and 'observed'. They are stored in the color map
            under the dataset's domain (``'secondary.<key>'``); keys not
            overridden fall back to the domain-scoped then standard colors of
            :attr:`COLOR_MAP`.
        labels : dict, optional
            Legend-label overrides for this dataset, keyed by the standard
            label keys. They are stored in the label map under the dataset's
            domain (``'secondary.<key>'``); keys not overridden fall back to
            the standard labels.
        draw_expected, draw_observed, draw_errorband : bool, optional
            Which components of this dataset to draw.

        Raises
        ------
        RuntimeError
            If a secondary dataset has already been added.
        """
        if self.additional_data:
            raise RuntimeError(
                'a secondary dataset is already set: at most two limit '
                'datasets may be drawn on one axis.'
            )
        domain = self.SECONDARY_DOMAIN
        if labels is not None:
            for key, label in labels.items():
                self.label_map[self.label_map.format(domain, key)] = label
        if colors is not None:
            for key, color in colors.items():
                self.color_map[self.color_map.format(domain, key)] = color
        self.additional_data.append({
            "data": self.parse_dataset(data),
            "draw_observed": draw_observed,
            "draw_expected": draw_expected,
            "draw_errorband": draw_errorband
        })

    def get_constraint_options(self, option:Optional[dict]=None) -> dict:
        """The ``'constraint_options'`` config entry with the per-call
        `option` overrides merged over it."""
        return combine_dict(self.get_target_config('constraint_options'),
                            option)

    def get_interval_and_length(self, x, y, scale_theory:bool=False):
        theo_x = np.linspace(np.min(x), np.max(x), self.config['theory_granularity'])
        use_signal_strength = self.get_constraint_options()['use_signal_strength']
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

    def draw_constraint(self, ax, data:pd.DataFrame,
                        xlabel:str="",
                        scale_theory:bool=False,
                        draw_expected:bool=True,
                        draw_observed:bool=True,
                        draw_interval:bool=True,
                        draw_length:bool=True,
                        option:Optional[dict]=None):
        option = self.get_constraint_options(option)
        loc = option['loc']
        dy  = option['dy']
        texts = []
        x = data.index.values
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
                    f'{key}_interval',
                    values={'xlabel': xlabel,
                            'lower_interval': interval[0],
                            'upper_interval': interval[1]})
                interval_str = interval_str.replace('-inf', r'N.A.').replace('inf', 'N.A.')
                texts.append(interval_str)
            if draw_length and (length is not None):
                texts.append(self.get_target_label(
                    f'{key}_length', values={'length': length}))
        annotate_styles = self.get_target_styles('annotate')
        annotate_styles.setdefault('xycoords', 'axes fraction')
        for i, text in enumerate(texts):
            ax.annotate(text, (loc[0], loc[1] - i * dy), **annotate_styles)

    def draw(self, column:Optional[str]=None, xlabel:str="", ylabel:str="",
             ylim=None, xlim=None, scale_theory:bool=False, logx:bool=False,
             logy:bool=False, draw_expected:bool=True, draw_observed:bool=True,
             draw_errorband:bool=True,
             draw_theory_curve:bool=False, draw_interval:bool=False,
             draw_length:bool=False, legend_order:Optional[list]=None):
        """Draw the limit-vs-scan-parameter plot.

        Parameters
        ----------
        column : Optional[str], default None
            Take the x values from this data column instead of the index.
        xlabel, ylabel : str, default ""
            Axis labels.
        ylim, xlim : Optional[tuple], default None
            Axis ranges.
        scale_theory : bool, default False
            Multiply every limit by the theory function's scale factor.
        logx, logy : bool, default False
            Use a logarithmic axis.
        draw_expected : bool, default True
            Draw the primary dataset's expected-limit line.
        draw_observed : bool, default True
            Draw the primary dataset's observed-limit line.
        draw_errorband : bool, default True
            Draw the primary dataset's 1/2 sigma bands.
        draw_theory_curve : bool, default False
            Add the theory prediction as a 'curve' artist (requires the
            theory function; skipped when a 'curve' artist is already
            registered).
        draw_interval : bool, default False
            Annotate the allowed interval(s) of the scan parameter.
        draw_length : bool, default False
            Annotate the total allowed length of the scan parameter.
        legend_order : Optional[list], default None
            Legend entry names, taken verbatim (unknown names are
            skipped); defaults to the handle registration order.

        Returns
        -------
        Axes
        """
        ax = self.draw_frame()

        # the two datasets are scoped only when both are drawn, so a single
        # dataset resolves from the bare keys
        primary_domain = self.PRIMARY_DOMAIN if self.additional_data else None

        for entry in self.additional_data:
            data_i = entry["data"].copy().sort_index()
            self.draw_single_data(ax, data_i, column=column,
                                  logx=logx, logy=logy,
                                  scale_theory=scale_theory,
                                  draw_expected=entry["draw_expected"],
                                  draw_observed=entry["draw_observed"],
                                  draw_errorband=entry["draw_errorband"],
                                  domain=self.SECONDARY_DOMAIN)

        self.draw_single_data(ax, self.data, column=column,
                              logx=logx, logy=logy,
                              scale_theory=scale_theory,
                              draw_expected=draw_expected,
                              draw_observed=draw_observed,
                              draw_errorband=draw_errorband,
                              domain=primary_domain)

        if draw_theory_curve and (self.theory_func is not None) and ('curve' not in self._artists):
            x = self.data.index.values
            xmin, xmax = np.min(x), np.max(x)
            theo_x = np.linspace(xmin, xmax, self.config['theory_granularity'] + 1)
            theo_x, theo_y, theo_yerrlo, theo_yerrhi = self.get_theory_prediction(theo_x)
            self.add_curve(theo_x, theo_y, theo_yerrlo, theo_yerrhi,
                           offset_error=self._theory_offset_error)

        # the curve, highlight and any other registered artists are drawn
        # and legend-registered centrally
        self.draw_artists(ax)

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)

        if ylim is not None:
            ax.set_ylim(*ylim)
        if xlim is not None:
            ax.set_xlim(*xlim)

        if self.additional_data:
            legend_domains = [self.PRIMARY_DOMAIN, self.SECONDARY_DOMAIN]
        else:
            legend_domains = [None]

        # border for the legend
        border_styles = self.get_target_styles('legend_border')
        border_styles['facecolor'] = 'none'
        border_leg = patches.Rectangle((0, 0), 1, 1, **border_styles)

        for domain in legend_domains:
            self.add_legend_decoration(border_leg, ['1sigma', '2sigma'], domain=domain)

        # a curve drawn with an error band registers a (fill, line) tuple
        # handle; box every such registered artist in the legend (the sigma
        # bands are decorated per domain above)
        band_curve_names = [name for name in self._artists
                            if isinstance(self.get_handle(name), tuple)]
        if band_curve_names:
            self.add_legend_decoration(border_leg, band_curve_names)

        if draw_interval or draw_length:
            self.draw_constraint(ax, self.data, xlabel=xlabel,
                                 scale_theory=scale_theory,
                                 draw_expected=draw_expected,
                                 draw_observed=draw_observed,
                                 draw_interval=draw_interval,
                                 draw_length=draw_length)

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
