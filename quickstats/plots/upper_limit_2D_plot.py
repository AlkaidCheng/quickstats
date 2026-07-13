from typing import Optional, Union
from collections.abc import Callable

import numpy as np
import pandas as pd

import matplotlib.patches as patches

from quickstats.plots import AbstractPlot
from quickstats.plots.artists import ErrorBand, Point
from quickstats.utils.common_utils import combine_dict
from quickstats.maths.interpolation import get_intervals_between_curves

class UpperLimit2DPlot(AbstractPlot):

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
        # sigma-band fills. The base entry styles every band; the
        # '<domain>.fill_between' entries add the hatch/transparency that
        # distinguish two overlaid datasets: 'overlaid' styles the primary
        # dataset when additional datasets are drawn on top of it, while each
        # additional dataset uses its own legend domain ('extra_data_<N>').
        # Only the first additional dataset ('extra_data_1') carries class
        # defaults; further datasets fall back to the base entry (mirroring
        # COLOR_MAP), so their hatch/alpha must be set through
        # '<domain>.fill_between'. These overrides apply only when draw()'s
        # draw_hatch is enabled.
        'fill_between': {
            'alpha': 1
        },
        'overlaid.fill_between': {
            'hatch': '\\\\\\',
            'alpha': 0.9
        },
        'extra_data_1.fill_between': {
            'hatch': '///',
            'alpha': 0.8
        }
    }

    COLOR_MAP = {
        '2sigma': '#FDC536',
        '1sigma': '#4AD9D9',
        'expected': 'k',
        'observed': 'k',
        # first-additional-dataset overrides; keys not listed (and further
        # datasets) fall back to the standard colors
        'extra_data_1.expected': 'r',
        'extra_data_1.observed': 'r'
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
        'highlight': 'SM prediction'
    }

    CONFIG = {
        'theory_granularity': 1000,
        'constraint_options': {
            'loc': (0.05, 0.25),
            'dy': 0.06,
            'decimal_place': 2,
            'use_signal_strength': True,
            'expected_interval_fmt': r'Expected: {xlabel}$\in [{lower_interval:.{decimal_place}f}'
                                     r', {upper_interval:.{decimal_place}f}]$',
            'observed_interval_fmt': r'Observed: {xlabel}$\in [{lower_interval:.{decimal_place}f}'
                                     r', {upper_interval:.{decimal_place}f}]$',
            'expected_length_fmt': r'Allowed range: {length:.{decimal_place}f}',
            'observed_length_fmt': r'Allowed range: {length:.{decimal_place}f}'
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
                 config:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 analysis_label_options:Optional[Union[dict, str]]='default'):
        """
        Parameters
        ----------
        data : pandas.DataFrame
            Upper limit data indexed by the scan parameter, with the expected
            limit in column '0', the sigma bands in columns '-2', '-1', '1',
            '2', and the observed limit in column 'obs'.
        additional_data : list of dict, optional
            Additional limit datasets overlaid on the same axis; each entry
            holds the keyword arguments of :meth:`add_data`.
        theory_func : callable, optional
            Theory prediction as a function of the scan parameter, used for
            the theory curve and for scaling limits to the prediction.
        color_map : dict, optional
            Overrides for the standard colors, keyed by '2sigma', '1sigma',
            'expected' and 'observed'. Colors of an additional dataset are
            remapped with keys scoped to the dataset's legend domain,
            ``'extra_data_<N>.<key>'``; a key without a domain-scoped entry
            falls back to the standard color.
        label_map : dict, optional
            Overrides for the standard legend labels. The standard keys are
            '2sigma', '1sigma', 'expected', 'observed', 'curve' (the theory
            curve) and 'highlight' (the highlighted marker). The curve and
            highlight labels are keyed by the artist's registry name, so
            ``add_curve(name=...)`` / ``add_highlight(name=...)`` resolve a
            label from ``label_map[name]``. Labels of an additional dataset are
            remapped with keys scoped to the dataset's legend domain,
            ``'extra_data_<N>.<key>'``, where N is the 1-based position of the
            dataset — e.g. ``{'extra_data_1.expected': 'Run 2 expected'}``. A
            key without a domain-scoped entry falls back to the standard label.
        config : dict, optional
            Plot configuration overrides. See :attr:`UpperLimit2DPlot.CONFIG`.
        styles : dict or str, optional
            Global styles for plot elements. The sigma-band fills are styled
            through the ``'fill_between'`` entry, with the hatch and
            transparency that distinguish overlaid datasets set per dataset
            (``'<domain>.fill_between'``) — ``'overlaid'`` for the primary
            dataset when additional datasets are drawn on top of it, and
            ``'extra_data_<N>'`` for the N-th additional dataset (only
            ``'extra_data_1'`` carries class defaults; further datasets fall
            back to the base entry). The expected and observed limit lines use
            the ``'expected.plot'`` / ``'observed.plot'`` entries, the theory
            curve the ``'curve.plot'`` / ``'curve.fill_between'`` entries, and
            the highlighted marker the ``'highlight.plot'`` entry. See
            :attr:`UpperLimit2DPlot.STYLES` for the defaults.
        analysis_label_options : dict or str, optional
            Options for analysis-label rendering.
        """
        super().__init__(color_map=color_map,
                         label_map=label_map,
                         config=config,
                         styles=styles,
                         analysis_label_options=analysis_label_options)
        self.data = self._process_data(data)

        self.additional_data = []
        if additional_data is not None:
            for _data in additional_data:
                self.add_data(**_data)

        self.set_theory_function(theory_func)

    def _process_data(self, data:pd.DataFrame):
        data = data.copy()
        data.index = data.index.astype(float)
        data = data.sort_index()
        return data

    def set_theory_function(self, func:Optional[Callable]=None):
        if func is None:
            self._theory_func = None
            return
        if not isinstance(func, Callable):
            raise TypeError('theory function must be callable')
        self._theory_func = func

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
                  label:Optional[str]=None,
                  name:str='curve',
                  line_styles:Optional[dict]=None,
                  fill_styles:Optional[dict]=None):
        # `name` is the artist's target identity; 'curve' is its kind. The line
        # and its optional band resolve at draw time from the 'curve.<key>' kind
        # defaults (darkred line, opaque darkpink band) then the per-name
        # '<name>.<key>' entries, with line_styles / fill_styles on top; nothing
        # is baked here, so styles / label_map edits before draw() take effect.
        # A no-band curve takes the band's fill color for its line, and the
        # label defaults to label_map[name]. Registering several names draws
        # several independently-styled curves; re-registering a name replaces it.
        if not name:
            raise ValueError('`name` must be a non-empty string.')
        styles_map = {}
        if line_styles is not None:
            styles_map['plot'] = combine_dict(line_styles)
        if fill_styles is not None:
            styles_map['fill_between'] = combine_dict(fill_styles)
        artist = ErrorBand(x=x, y=y, yerrlo=yerrlo, yerrhi=yerrhi, label=label,
                           base_domain='curve', merge_base=False,
                           line_takes_fill_color=True, styles_map=styles_map or None)
        self.add_artist(artist, name=name, overwrite=True)

    def add_highlight(self, x:float, y:float, label:Optional[str]=None,
                      name:str='highlight', styles:Optional[dict]=None):
        # `name` is the artist's target identity; 'highlight' is its kind. The
        # marker resolves at draw time from the 'highlight.plot' kind default
        # (the star) then the per-name '<name>.plot' entry, with a styles
        # override on top; nothing is baked here. The label defaults to
        # label_map[name]. Registering several names draws several markers, each
        # inheriting the kind default; re-registering a name replaces it.
        if not name:
            raise ValueError('`name` must be a non-empty string.')
        override = combine_dict(styles) if styles is not None else None
        artist = Point(x=x, y=y, label=label, base_domain='highlight',
                       merge_base=False, styles=override)
        self.add_artist(artist, name=name, overwrite=True)

    def _resolve_color_label(self, styles:dict, key:str,
                             domain:Optional[str]=None,
                             color_attr:str='color') -> dict:
        """
        Layer ``color_map`` / ``label_map`` over the styles-resolved color and
        label, but only when they hold an entry -- so the precedence is the
        STYLES base entry, then the ``styles_map`` domain (both already merged
        into ``styles`` by :meth:`get_target_styles`), then ``color_map`` /
        ``label_map`` on top. ``styles`` is modified in place and returned.
        """
        color = self.get_target_color(key, domain)
        if color is not None:
            styles[color_attr] = color
        label = self.get_target_label(key, domain)
        if label is not None:
            styles['label'] = label
        return styles

    def draw_single_data(self, ax, data:pd.DataFrame,
                         column:Optional[str]=None,
                         scale_theory:bool=False,
                         logx:bool=False,
                         logy:bool=False,
                         draw_expected:bool=True,
                         draw_observed:bool=True,
                         fill_domain:Optional[str]=None,
                         draw_errorband:bool=True,
                         config:Optional[dict]=None,
                         domain:Optional[str]=None):
        # per-dataset config carries non-artist settings for this dataset;
        # artist options are resolved from the styles surface below
        if config is None:
            config = self.config
        else:
            config = combine_dict(self.config, config)

        if column is None:
            x = data.index.astype(float).values
        else:
            x = data[column].values

        if (not scale_theory) or (self.theory_func is None):
            scale_factor = 1.0
        else:
            _, scale_factor, _, _ = self.get_theory_prediction(x)

        handle_observed = handle_expected = handle_1sigma = handle_2sigma = None

        # draw +- 1, 2 sigma bands. `domain` is the dataset's target (colors,
        # labels, legend); `fill_domain` targets the band fill styles for the
        # hatch/transparency that distinguish overlaid datasets -- a separate
        # target because the primary dataset keeps the standard colors (domain
        # None) but takes the 'overlaid' hatch (fill_domain 'overlaid')
        if draw_errorband:
            band_styles = self.get_target_styles('fill_between', fill_domain)
            y_n1sigma = data['-1'].values * scale_factor
            y_n2sigma = data['-2'].values * scale_factor
            y_p1sigma = data['1'].values  * scale_factor
            y_p2sigma = data['2'].values  * scale_factor
            styles_2sigma = self._resolve_color_label(dict(band_styles), '2sigma', domain, 'facecolor')
            handle_2sigma = ax.fill_between(x, y_n2sigma, y_p2sigma, **styles_2sigma)
            styles_1sigma = self._resolve_color_label(dict(band_styles), '1sigma', domain, 'facecolor')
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
            y_obs = data['obs'].values * scale_factor
            observed_styles = self._resolve_color_label(
                self.get_target_styles('plot', 'observed'), 'observed', domain)
            handle_observed = draw_fn(x, y_obs, **observed_styles)[0]

        if draw_expected:
            y_exp = data['0'].values  * scale_factor
            expected_styles = self._resolve_color_label(
                self.get_target_styles('plot', 'expected'), 'expected', domain)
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
                 draw_errorband:bool=False,
                 config:Optional[dict]=None):
        """
        Add an additional limit dataset to overlay on the same axis.

        Parameters
        ----------
        data : pandas.DataFrame
            Limit data in the same format as the primary data.
        colors : dict, optional
            Color overrides for this dataset, keyed by '2sigma', '1sigma',
            'expected' and 'observed'. They are stored in the color map
            under the dataset's legend domain (``'extra_data_<N>.<key>'``);
            keys not overridden fall back to the domain-scoped then
            standard colors of :attr:`COLOR_MAP`.
        labels : dict, optional
            Legend-label overrides for this dataset, keyed by the standard
            label keys. They are stored in the label map under the dataset's
            legend domain (``'extra_data_<N>.<key>'``); keys not overridden
            fall back to the standard labels.
        draw_expected, draw_observed, draw_errorband : bool, optional
            Which components of this dataset to draw.
        config : dict, optional
            Per-dataset plot configuration overrides (non-artist settings);
            artist styling for an additional dataset is set through the styles
            surface under its ``'extra_data_<N>'`` domain.
        """
        domain = f'extra_data_{len(self.additional_data) + 1}'
        if labels is not None:
            for key, label in labels.items():
                self.label_map[self.label_map.format(domain, key)] = label
        if colors is not None:
            for key, color in colors.items():
                self.color_map[self.color_map.format(domain, key)] = color
        config = {
            "data": self._process_data(data),
            "draw_observed": draw_observed,
            "draw_expected": draw_expected,
            "draw_errorband": draw_errorband,
            "config": config
        }
        self.additional_data.append(config)

    def get_interval_and_length(self, x, y, scale_theory:bool=False):
        theo_x = np.linspace(np.min(x), np.max(x), self.config['theory_granularity'])
        use_signal_strength = self.config['constraint_options']['use_signal_strength']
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
        if option is None:
            option = self.config['constraint_options']
        decimal_place = option['decimal_place']
        loc = option['loc']
        dy  = option['dy']
        texts = []
        x = data.index.values
        for flag, column, key in [(draw_expected, '0', 'expected'),
                                  (draw_observed, 'obs', 'observed')]:
            if not flag:
                continue
            y = data[column].values
            interval, length = self.get_interval_and_length(x, y, scale_theory=scale_theory)
            if draw_interval and (interval is not None):
                interval_str = option[f'{key}_interval_fmt'].format(xlabel=xlabel,
                                                                    lower_interval=interval[0],
                                                                    upper_interval=interval[1],
                                                                    decimal_place=decimal_place)
                interval_str = interval_str.replace('-inf', r'N.A.').replace('inf', 'N.A.')
                texts.append(interval_str)
            if draw_length and (length is not None):
                interval_str = option[f'{key}_length_fmt'].format(length=length, decimal_place=decimal_place)
                texts.append(interval_str)
        for i, text in enumerate(texts):
            ax.annotate(text, (loc[0], loc[1] - i * dy), xycoords='axes fraction',
                        **self.styles['annotate'])

    def _get_candidate_columns(self, data:pd.DataFrame):
        cols = [col for col in data.columns if col not in ['-2', '-1', '0', '1', '2', 'obs', 'inj']]
        return cols

    def draw(self, column:Optional[str]=None, xlabel:str="", ylabel:str="",
             ylim=None, xlim=None, scale_theory:bool=False, logx:bool=False,
             logy:bool=False, draw_expected:bool=True, draw_observed:bool=True,
             draw_errorband:bool=True, draw_hatch:bool=True,
             draw_theory_curve:bool=False, draw_interval:bool=False,
             draw_length:bool=False, legend_order:Optional[list]=None):

        ax = self.draw_frame()

        if len(self.additional_data) > 0:
            for idx, config in enumerate(self.additional_data):
                data_i = config["data"].copy().sort_index()
                domain = f'extra_data_{idx + 1}'
                # the band hatch/transparency come from the dataset's
                # '<domain>.fill_between' styles, applied only when hatching
                # is enabled
                fill_domain = domain if draw_hatch else None
                self.draw_single_data(ax, data_i, column=column,
                                      logx=logx, logy=logy,
                                      scale_theory=scale_theory,
                                      draw_expected=config["draw_expected"],
                                      draw_observed=config["draw_observed"],
                                      fill_domain=fill_domain,
                                      draw_errorband=config["draw_errorband"],
                                      domain=domain,
                                      config=config["config"])
            # the primary dataset picks up the 'overlaid' hatch/transparency
            # when it is drawn on top of the additional datasets
            primary_fill_domain = 'overlaid' if draw_hatch else None
        else:
            primary_fill_domain = None

        self.draw_single_data(ax, self.data, column=column,
                              logx=logx, logy=logy,
                              scale_theory=scale_theory,
                              draw_expected=draw_expected,
                              draw_observed=draw_observed,
                              fill_domain=primary_fill_domain,
                              draw_errorband=draw_errorband)

        if draw_theory_curve and (self.theory_func is not None) and ('curve' not in self._artists):
            x = self.data.index.values
            xmin, xmax = np.min(x), np.max(x)
            theo_x = np.linspace(xmin, xmax, self.config['theory_granularity'] + 1)
            theo_x, theo_y, theo_yerrlo, theo_yerrhi = self.get_theory_prediction(theo_x)
            self.add_curve(theo_x, theo_y, theo_yerrlo, theo_yerrhi)

        # the curve, highlight and any other registered artists are drawn
        # and legend-registered centrally
        self.draw_artists(ax)

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)

        if ylim is not None:
            ax.set_ylim(*ylim)
        if xlim is not None:
            ax.set_xlim(*xlim)

        legend_domains = [None] + [f'extra_data_{idx + 1}'
                                   for idx in range(len(self.additional_data))]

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
