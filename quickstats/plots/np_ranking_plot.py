import os
import glob
import json
from collections.abc import Iterable
from dataclasses import replace
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from quickstats import semistaticmethod
from quickstats.maths.numerics import ceildiv
from quickstats.plots.abstract_plot import AbstractPlot
from quickstats.plots.artists import AnalysisLabel
from quickstats.plots.core import DataFormat, as_dataframe
from quickstats.plots.colors import ColorType
from quickstats.plots.template import (
    centralize_axis,
    draw_hatches,
    format_axis_ticks,
)


class NPRankingPlot(AbstractPlot):
    """
    Plot nuisance parameter pulls and their prefit/postfit impact ranking.

    Each nuisance parameter occupies one row: its pull (and one-standard-
    deviation error) is drawn on the bottom axis, and its impact on the POI
    as horizontal bars on a twin top axis. The standard styling targets are
    ``pull``, ``one_sigma``, ``prefit_1``, ``prefit_2``, ``postfit_1`` and
    ``postfit_2``, where ``_1``/``_2`` mean correlated/anticorrelated impact
    when ``correlation`` is on and the +1/-1 sigma variations otherwise.
    Their styles resolve from the ``'<target>.<artist>'`` styles keys and
    their legend labels from ``label_map`` (with ``'sigma.<target>'``
    entries used when ``correlation`` is off); colors resolve from
    ``color_map`` except for the outline-only prefit bars, whose visible
    color is their styles ``edgecolor``.

    An analysis label added through
    :meth:`~AbstractPlot.add_analysis_label` is adapted to each page: the
    rank range is appended to its extra text while the ``ranking_label``
    config option is on, and with ``transform_y='data'`` its ``loc[1]`` is
    in row heights.

    Parameters
    ----------
    data : pandas.DataFrame or str, optional
        The pull results: either a DataFrame carrying the columns produced
        by :meth:`extract_pull_results`, or the path to a directory holding
        the per-NP pull result JSON files, read by :meth:`load_data`.
    poi : str, optional
        Parameter of interest whose impacts are extracted from the pull
        results (directory sources only).
    template : str or dict, optional
        Template configuration (see :class:`AbstractPlot`): the class
        ships ``'default'`` and ``'trex'``; a configuration file path
        (JSON, YAML or TOML) or a dict holds override fragments. Explicit
        constructor options override the template; ``use_template``
        applies one to a built instance.
    color_map : dict, optional
        Color overrides for the color-mapped targets (``pull``,
        ``one_sigma``, ``postfit_1``, ``postfit_2`` and the ``1sigma`` /
        ``2sigma`` band colors), e.g. ``{'postfit_1': 'r'}``. The prefit
        bars are outline-only; recolor them through their edge color,
        ``styles_map={'prefit_1': {'bar': {'edgecolor': ...}}}``.
    label_map : dict, optional
        Label overrides, e.g. ``{'pull': 'Pull'}``. Legend labels of the
        impact bars use the bare keys in correlation mode and the
        ``'sigma.'``-prefixed keys otherwise; the axis labels are the
        ``xlabel`` and ``impact_xlabel`` keys (``%(poi)s`` is filled with
        the display POI), and the rank label template is ``ranking``.
    styles : dict, optional
        Global style overrides (e.g. ``{'figure': {'figsize': (8, 14)}}``).
    styles_map : dict, optional
        Per-target style overrides, e.g.
        ``{'pull': {'errorbar': {'marker': 's'}}}``.
    config : dict, optional
        Configuration overrides. The options: ``show_sigma`` (default
        True) draws the one-standard-deviation pull errors;
        ``show_prefit`` / ``show_postfit`` (True) draw the prefit/postfit
        impact bars, an impact type absent from the data being skipped;
        ``sigma_bands`` (False) draws the +-1 and +-2 sigma bands,
        forcing ``shade``, ``show_prefit`` and ``show_postfit`` off;
        ``sigma_lines`` (True) draws vertical reference lines at -1, 0
        and +1; ``shade`` (True) shades alternating rows;
        ``correlation`` (True) splits the impacts into
        correlated/anticorrelated instead of +1/-1 sigma variations;
        ``onesided`` (True) stacks same-signed impacts at half height
        instead of overlapping them; ``relative`` (False) shows impacts
        relative to the POI value; ``ranking_label`` (True) appends the
        rank range to the analysis label; ``ranking`` (True) sorts the
        rows by total postfit impact, largest first; ``combine_pdf``
        (True) combines all pages into a single PDF instead of one per
        page; ``fix_axis_scale`` (True) keeps the impact axis range of
        the first page on all pages.
    verbosity : int or str, optional
        Logging verbosity level.
    """

    parse_dataset = staticmethod(as_dataframe)
    DATA_FORMAT = DataFormat.SINGLE

    STYLES = {
        'figure': {
            'figsize': (8, 14),
            'dpi': 100,
        },
        'axis': {
            'labelsize': None,
            'offsetlabelsize': None,
            'tick_bothsides': False,
            'x_axis_styles': {
                'labelsize': 15,
            },
        },
        # keep matplotlib's own tick formatter and locator (the template's
        # numeric formatter would drop the trailing '.0' on the pull ticks)
        'xtick': {
            'format': None,
            'locator': '',
        },
        # the analysis label's additional texts (energy/lumi, extra text, the
        # rank label) anchor on the baseline; the template's 'top' would
        # shift them and the chained placement below the block
        'text': {
            'fontsize': 20,
            'verticalalignment': 'baseline',
        },
        'xlabel': {
            'fontsize': 18,
            'loc': 'right',
            'labelpad': None,
        },
        'xtick_params': {
            'direction': 'in',
            'labelsize': 15,
        },
        'ytick_params': {
            'which': 'both',
            'left': False,
            'right': False,
            'labelsize': 12,
        },
        'errorbar': {
            'ls': 'none',
            'marker': None,
            'markersize': 0,
            'linewidth': 2,
            'elinewidth': None,
            'capsize': 4,
            'capthick': 2,
        },
        'bar': {
            'align': 'edge',
        },
        'sigma_band': {
            'fill': True,
        },
        'sigma_line': {
            'color': 'gray',
            'linestyle': '--',
        },
        'shade': {
            'hatch': 'xxxxx',
            'color': 'gray',
            'alpha': 0.1,
            'fill': True,
        },
        'legend': {
            'loc': 'lower right',
            'frameon': False,
            'fontsize': 15,
        },
    }

    STYLES_MAP = {
        'pull': {
            'errorbar': {
                'marker': 'o',
                'markersize': 6,
                'zorder': 3.1,
            },
        },
        'one_sigma': {
            'errorbar': {
                'linewidth': 2.5,
                'zorder': 3.0,
            },
        },
        'prefit_1': {
            'bar': {
                'linewidth': 2,
                'edgecolor': '#000155',
                'alpha': 1,
                'hatch': None,
                'fill': False,
            },
        },
        'prefit_2': {
            'bar': {
                'linewidth': 2,
                'edgecolor': '#027734',
                'alpha': 1,
                'hatch': None,
                'fill': False,
            },
        },
        'postfit_1': {
            'bar': {
                'linewidth': 0,
                'alpha': 1,
                'hatch': None,
                'fill': True,
            },
        },
        'postfit_2': {
            'bar': {
                'linewidth': 0,
                'alpha': 1,
                'hatch': None,
                'fill': True,
            },
        },
        'impact': {
            'xlabel': {
                'labelpad': 10,
            },
        },
    }

    COLOR_MAP = {
        'pull': 'k',
        'one_sigma': 'r',
        'postfit_1': '#0094ff',
        'postfit_2': '#44ff94',
        '2sigma': 'yellow',
        '1sigma': 'lime',
    }

    LABEL_MAP = {
        'pull': 'Nuis. Param. Pull',
        'one_sigma': '1 standard deviation',
        'prefit_1': 'Prefit impact (correlated)',
        'prefit_2': 'Prefit impact (anticorrelated)',
        'postfit_1': 'Postfit impact (correlated)',
        'postfit_2': 'Postfit impact (anticorrelated)',
        'sigma.prefit_1': r'Prefit impact ($\theta = \hat{\theta}+\Delta\theta$)',
        'sigma.prefit_2': r'Prefit impact ($\theta = \hat{\theta}-\Delta\theta$)',
        'sigma.postfit_1': r'Postfit impact ($\theta = \hat{\theta}+\Delta\hat{\theta}$)',
        'sigma.postfit_2': r'Postfit impact ($\theta = \hat{\theta}-\Delta\hat{\theta}$)',
        'xlabel': r'$(\hat{\theta}-\theta_0)/\Delta\theta$',
        'impact_xlabel': r'$\Delta$ %(poi)s',
        'relative.impact_xlabel': r'$\Delta$ %(poi)s/%(poi)s',
        'ranking': 'Rank %(rank_start)d to %(rank_end)d',
    }

    CONFIG = {
        'show_sigma': True,
        'show_prefit': True,
        'show_postfit': True,
        'sigma_bands': False,
        'sigma_lines': True,
        'shade': True,
        'correlation': True,
        'onesided': True,
        'relative': False,
        'ranking_label': True,
        'ranking': True,
        'combine_pdf': True,
        'fix_axis_scale': True,
    }

    LEGEND_ORDER = (
        'pull',
        'one_sigma',
        'prefit_1',
        'prefit_2',
        'postfit_1',
        'postfit_2',
    )

    TEMPLATES = {
        'default': {},
        'trex': {
            'color_map': {
                'postfit_1': '#00FFFF',
                'postfit_2': '#6495ED',
            },
            'styles_map': {
                'prefit_1': {'bar': {'edgecolor': '#00FFFF', 'alpha': 0.6}},
                'prefit_2': {'bar': {'edgecolor': '#6495ED', 'alpha': 0.6}},
                'postfit_1': {'bar': {'alpha': 0.6}},
                'postfit_2': {'bar': {'alpha': 0.6}},
            },
        },
    }

    RESERVED_NAMES = frozenset({
        'correlation', 'sigma', 'relative', 'impact', 'ranking', 'xlabel',
        'impact_xlabel',
    })

    def __init__(
        self,
        data: Optional[Union[pd.DataFrame, str]] = None,
        poi: Optional[str] = None,
        template: Optional[Union[str, dict[str, Any]]] = None,
        color_map: Optional[dict[str, ColorType]] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, dict[str, Any]]] = None,
        config: Optional[dict[str, Any]] = None,
        verbosity: Optional[Union[int, str]] = None,
    ):
        super().__init__(
            template=template,
            color_map=color_map,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            config=config,
            verbosity=verbosity if verbosity is not None else 'INFO',
        )
        for name in ('pull', 'one_sigma', 'prefit_1', 'prefit_2',
                     'postfit_1', 'postfit_2', '1sigma', '2sigma'):
            self._register_name(name, 'target')
        # loaded after the standard names, since a directory source is read
        # here rather than by the constructor's data argument
        self.load_data(data, poi=poi)

    @semistaticmethod
    def _extract_pull_result(self, filename: str, poi: str = None):
        with open(filename) as file:
            data = json.load(file)
        result = {}
        nuis_data = data['nuis']
        nuis_name = nuis_data['name']
        result['nuis_label']  = nuis_name
        result['nuis_val']    = nuis_data['theta_hat'] - nuis_data['theta_0']
        result['nuis_up']     = nuis_data['theta_errhi']
        result['nuis_down']   = nuis_data['theta_errlo']
        result['nuis_prefit'] = nuis_data['theta_errprefit']
        result['nuis_val']    /= result['nuis_prefit']
        result['nuis_up']     /= result['nuis_prefit']
        result['nuis_down']   /= result['nuis_prefit']
        result['nuis_prefit'] /= result['nuis_prefit']
        if data['fit_status']['uncond_fit'] < 0:
            self.stdout.warning(f'Unconditional fit failed during the evaluation of pulls for the NP "{nuis_name}".')
        if poi:
            poi_data = data['poi']
            if poi_data['name'] != poi:
                raise ValueError(f'No impact evaluated for the POI "{poi}" in the file {filename}')
            result['poi_hat']             = poi_data['mu_hat']
            result['impact_postfit_up']   = poi_data['up']
            result['impact_postfit_down'] = poi_data['down']
            result['impact_prefit_up']    = poi_data['up_nom']
            result['impact_prefit_down']  = poi_data['down_nom']
            if data['fit_status']['sigma_up_postfit'] < 0:
                self.stdout.warning(f'Fit failed during the evaluation of postfit +1 sigma impact for the '
                                    f'NP "{nuis_name}" on the POI "{poi}".')
            if data['fit_status']['sigma_down_postfit'] < 0:
                self.stdout.warning(f'Fit failed during the evaluation of postfit -1 sigma impact for the '
                                    f'NP "{nuis_name}" on the POI "{poi}".')
            if data['fit_status']['sigma_up_prefit'] < 0:
                self.stdout.warning(f'Fit failed during the evaluation of prefit +1 sigma impact for the '
                                    f'NP "{nuis_name}" on the POI "{poi}".')
            if data['fit_status']['sigma_down_prefit'] < 0:
                self.stdout.warning(f'Fit failed during the evaluation of prefit -1 sigma impact for the '
                                    f'NP "{nuis_name}" on the POI "{poi}".')
        return result

    @semistaticmethod
    def extract_pull_results(self, input_dir: str, poi: str = None):
        """Collect the per-NP pull result JSON files of a directory into a
        DataFrame, deriving the impact columns for `poi` when given."""
        if not os.path.exists(input_dir):
            raise FileNotFoundError(f'input directory {input_dir} does not exist')
        if not os.path.isdir(input_dir):
            raise ValueError(f'{input_dir} is not a directory')
        input_files = glob.glob(os.path.join(input_dir, "*.json"))
        pull_results = []
        for input_file in input_files:
            result = self._extract_pull_result(input_file, poi)
            pull_results.append(result)
        df = pd.DataFrame(pull_results)
        if poi:
            df['impact_postfit_up']   -= df['poi_hat']
            df['impact_postfit_down'] -= df['poi_hat']
            df['impact_prefit_up']    -= df['poi_hat']
            df['impact_prefit_down']  -= df['poi_hat']
            df['impact_postfit_total'] = abs(df['impact_postfit_up']) + abs(df['impact_postfit_down'])
            df['impact_prefit_total']  = abs(df['impact_prefit_up']) + abs(df['impact_prefit_down'])
        return df

    def load_data(
        self,
        data: Optional[Union[pd.DataFrame, str]] = None,
        poi: Optional[str] = None
    ) -> None:
        """
        Load the pull results, from a DataFrame or from a directory.

        Parameters
        ----------
        data : pandas.DataFrame or str, optional
            The pull results, or the path to a directory of per-NP pull
            result files, which is read with :meth:`extract_pull_results`.
            None loads nothing.
        poi : str, optional
            Parameter of interest whose impacts are extracted while reading a
            directory; ignored for results already collected into a frame.
        """
        if isinstance(data, (str, os.PathLike)):
            data = self.extract_pull_results(data, poi=poi)
        super().load_data(data)

    @staticmethod
    def get_processed_data(df, num=None, threshold=None, ranking=True):
        """Prepare the rows to draw: when `ranking` is on, sort them by
        total postfit impact, largest first; drop rows whose total postfit
        impact is below `threshold`; keep the top `num` rows; return them
        bottom row first."""
        processed_df = df.copy()
        if 'impact_postfit_total' in processed_df:
            if ranking:
                processed_df.sort_values('impact_postfit_total', ascending=False, inplace=True)
            if threshold is not None:
                processed_df = processed_df[processed_df['impact_postfit_total'] >= threshold]
        if num is not None:
            processed_df = processed_df.head(num)
        processed_df = processed_df.iloc[::-1]
        return processed_df

    def _setup_axes(self, ax_pull: Axes, ax_impact: Axes) -> None:
        """Layer the pull axis over the impact axis and apply the tick
        parameter styles."""
        ax_impact.set_zorder(ax_pull.get_zorder() - 1)
        ax_pull.patch.set_visible(False)
        ytick_params = self.get_target_styles('ytick_params')
        ax_pull.tick_params(axis='y', **ytick_params)
        xtick_params = self.get_target_styles('xtick_params')
        ax_pull.tick_params(axis='x', **xtick_params)
        ax_impact.tick_params(axis='x', **xtick_params)

    def _draw_pulls(
        self,
        ax: Axes,
        data: pd.DataFrame,
        height: float,
        show_sigma: bool,
    ) -> dict[str, Any]:
        """Draw the pull markers (and the one-standard-deviation errors) and
        return their legend handles."""
        n = len(data)
        y = np.arange(n) * height
        handles = {}
        pull_styles = self.get_target_styles('errorbar', target='pull')
        handles['pull'] = ax.errorbar(
            data['nuis_val'], y, yerr=None,
            xerr=[abs(data['nuis_down']), abs(data['nuis_up'])],
            **pull_styles
        )
        if show_sigma:
            sigma_styles = self.get_target_styles('errorbar', target='one_sigma')
            handles['one_sigma'] = ax.errorbar(
                data['nuis_val'], y, yerr=None,
                xerr=[abs(data['nuis_prefit']), abs(data['nuis_prefit'])],
                **sigma_styles
            )
        return handles

    def _draw_impacts(
        self,
        ax: Axes,
        data: pd.DataFrame,
        show_prefit: bool,
        show_postfit: bool,
        correlation: bool,
        onesided: bool,
        relative: bool,
        height: float,
        spacing: float,
    ) -> dict[str, Any]:
        """Draw the impact bars and return one legend handle per target.

        For each of the prefit/postfit impact types, the ``_1`` bars hold the
        correlated (or +1 sigma) impacts and the ``_2`` bars the
        anticorrelated (or -1 sigma) ones. A negative-valued impact bar spans
        from its value to zero and a positive-valued one from zero to its
        value; with `onesided`, rows whose impacts share a sign stack the two
        types at half height instead of overlapping them.
        """
        n = len(data)
        handles = {}
        impact_types = []
        if show_postfit:
            impact_types.append('postfit')
        if show_prefit:
            impact_types.append('prefit')
        if relative and impact_types:
            if 'poi_hat' not in data.columns:
                raise ValueError(
                    "relative impacts require a 'poi_hat' column in the data"
                )
            poi_hat = np.abs(data['poi_hat'].values)
            if not np.all(poi_hat > 0):
                raise ValueError(
                    'relative impacts are undefined when the fitted POI value '
                    '(poi_hat) is zero or NaN'
                )
        for impact_type in impact_types:
            prefix = f'impact_{impact_type}'
            impact_down = data[f'{prefix}_down'].values
            impact_up = data[f'{prefix}_up'].values
            if relative:
                impact_down = impact_down / poi_hat
                impact_up = impact_up / poi_hat

            if correlation:
                neg_type1 = (impact_down <= 0)
                pos_type1 = (impact_up >= 0)
                neg_type2 = ~pos_type1
                pos_type2 = ~neg_type1
                x_neg_type1 = impact_down[neg_type1]
                x_pos_type1 = impact_up[pos_type1]
                x_neg_type2 = impact_up[neg_type2]
                x_pos_type2 = impact_down[pos_type2]
            else:
                neg_type1 = impact_up < 0
                pos_type1 = impact_up > 0
                neg_type2 = impact_down < 0
                pos_type2 = impact_down > 0
                x_neg_type1 = impact_up[neg_type1]
                x_pos_type1 = impact_up[pos_type1]
                x_neg_type2 = impact_down[neg_type2]
                x_pos_type2 = impact_down[pos_type2]

            y_type1 = np.arange(n) * height - height / 2 + spacing / 2
            y_type2 = y_type1.copy()
            w = height - spacing
            h = np.full((n), w, dtype=float)
            if onesided:
                all_neg = (impact_down < 0) & (impact_up < 0)
                all_pos = (impact_down > 0) & (impact_up > 0)
                h[all_neg] = w / 2
                h[all_pos] = w / 2
                # the type-1 bar sits above and the type-2 bar below
                y_type1[all_neg] = y_type1[all_neg] + w / 2
                y_type1[all_pos] = y_type1[all_pos] + w / 2

            for suffix, x_neg, neg_mask, x_pos, pos_mask, y_bottom in (
                ('1', x_neg_type1, neg_type1, x_pos_type1, pos_type1, y_type1),
                ('2', x_neg_type2, neg_type2, x_pos_type2, pos_type2, y_type2),
            ):
                key = f'{impact_type}_{suffix}'
                target = key if correlation else f'sigma.{key}'
                bar_styles = self.get_target_styles('bar', target=target)
                # a negative-valued bar spans [value, 0]; a positive one [0, value]
                x = np.concatenate([x_neg, np.zeros(len(x_pos))])
                widths = np.concatenate([np.abs(x_neg), x_pos])
                bottoms = np.concatenate([y_bottom[neg_mask], y_bottom[pos_mask]])
                heights = np.concatenate([h[neg_mask], h[pos_mask]])
                container = ax.bar(
                    x, height=heights, width=widths, bottom=bottoms,
                    **bar_styles
                )
                if len(container):
                    handles[key] = container
        return handles

    def _draw_sigma_bands(self, ax: Axes, ymax: float, height: float) -> None:
        """Draw the +-1 and +-2 sigma bands behind the pulls."""
        for target, xmin, width in (('2sigma', -2, 4), ('1sigma', -1, 2)):
            band_styles = self.get_target_styles('sigma_band', target=target)
            ax.add_patch(
                Rectangle(
                    (xmin, -height / 2), width, ymax * height + height / 2,
                    **band_styles
                )
            )

    def _draw_sigma_lines(self, ax: Axes, ymax: float, height: float) -> None:
        """Draw vertical reference lines at -1, 0 and +1."""
        line_styles = self.get_target_styles('sigma_line')
        y_values = [-height / 2, ymax * height - height / 2]
        for x in (-1, 1, 0):
            ax.add_line(Line2D([x, x], y_values, **line_styles))

    def _draw_np_labels(
        self,
        ax: Axes,
        data: pd.DataFrame,
        padding: int,
        height: float,
    ) -> None:
        """Label each row with its nuisance parameter name, leaving `padding`
        empty rows below the plot for the analysis label and legend."""
        n = len(data)
        y_ticks = np.arange(-padding, n + 1) * height
        y_ticks_label = np.concatenate(([''] * padding, data['nuis_label'], [''] * 1))
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_ticks_label, **self.get_target_styles('yticklabel'))
        ax.set_ylim((-padding * height, n * height + height / 2))

    def _adapt_analysis_label(
        self,
        artist: AnalysisLabel,
        n_rows: int,
        height: float,
        padding: int,
        rank_start: int,
        rank_end: int,
        ranking_label: bool,
    ) -> AnalysisLabel:
        """Return a copy of the analysis label artist adapted to the page:
        the rank range is appended to the extra text when `ranking_label` is
        on, and a transform_y='data' loc, whose loc[1] is in row heights, is
        converted to the axes fraction of the final y-limits."""
        changes: dict[str, Any] = {}
        if ranking_label:
            rank_text = self.get_target_label(
                'ranking',
                values={'rank_start': rank_start, 'rank_end': rank_end},
            )
            extra_texts = [artist.extra_text, rank_text]
            changes['extra_text'] = '//'.join(
                text for text in extra_texts if text
            ) or None
        if artist.transform_y == 'data':
            x, y = artist.loc
            ymin, ymax = -padding * height, n_rows * height + height / 2
            changes['loc'] = (x, (y * height - ymin) / (ymax - ymin))
            changes['transform_y'] = 'axis'
        return replace(artist, **changes)

    def draw(
        self,
        data: Optional[pd.DataFrame] = None,
        theta_max: float = 2,
        padding: int = 7,
        height: float = 1.0,
        spacing: float = 0.0,
        display_poi: str = r'$\mu$',
        rank_start: int = 1,
        legend_order: Optional[list[str]] = None,
    ) -> tuple[Axes, Axes]:
        r"""
        Draw one page of the ranking plot.

        :meth:`plot` drives this per page and writes the output files; call
        this directly to draw onto a figure. The display toggles (impacts,
        bands, shading, correlation mode, the rank label) are set through
        the constructor's `config` options.

        Parameters
        ----------
        data : pandas.DataFrame, optional
            The rows to draw, bottom row first (as returned by
            :meth:`get_processed_data`). Defaults to the loaded data, every
            row without a threshold cut, sorted per the ``ranking`` config
            option.
        theta_max : float, default 2
            Half-range of the pull axis.
        padding : int, default 7
            Number of empty rows kept below the plot for the analysis label
            and legend.
        height : float, default 1.0
            Row height in y data units; the row grid, the padding region,
            the sigma bands and the row shading all scale with it.
        spacing : float, default 0.0
            Vertical gap between impact bars; must be non-negative and
            smaller than `height`.
        display_poi : str, default ``r'$\mu$'``
            POI text filled into the ``%(poi)s`` label placeholders.
        rank_start : int, default 1
            Rank of the topmost row, used in the rank label.
        legend_order : list of str, optional
            Legend entry names, taken verbatim; defaults to the class
            ``LEGEND_ORDER`` with registered artists trailing.

        Returns
        -------
        (Axes, Axes)
            The pull axis and the impact axis.
        """
        if height <= 0:
            raise ValueError(f'height must be positive, got {height}')
        if not (0 <= spacing < height):
            raise ValueError(
                f'spacing must be non-negative and smaller than the row '
                f'height ({height}), got {spacing}'
            )
        if data is None:
            if self.data is None:
                raise ValueError('no data to draw')
            data = self.get_processed_data(
                self.data, ranking=self.config['ranking']
            )
        show_sigma = self.config['show_sigma']
        sigma_bands = self.config['sigma_bands']
        sigma_lines = self.config['sigma_lines']
        shade = self.config['shade']
        correlation = self.config['correlation']
        onesided = self.config['onesided']
        relative = self.config['relative']
        ranking_label = self.config['ranking_label']
        # an impact type is drawn only when configured and present in the data
        show_prefit = self.config['show_prefit'] and ('impact_prefit_up' in data.columns)
        show_postfit = self.config['show_postfit'] and ('impact_postfit_up' in data.columns)
        if sigma_bands:
            shade, show_prefit, show_postfit = False, False, False

        self.reset_metadata()
        # a registered analysis label is drawn from a per-page adapted copy
        # (the rank range, the row-height loc scaling); the pristine artist
        # is restored after the draw so a later page adapts the original
        pristine_label = self._artists.get('analysis_label')
        if pristine_label is not None:
            adapted_label = self._adapt_analysis_label(
                pristine_label,
                n_rows=len(data),
                height=height,
                padding=padding,
                rank_start=rank_start,
                rank_end=rank_start + len(data) - 1,
                ranking_label=ranking_label,
            )
            self.add_artist(
                adapted_label,
                name='analysis_label',
                axis_index=self.artist_axis_indices.get('analysis_label', 0),
                overwrite=True,
            )
        ax_pull = self.draw_frame()
        ax_impact = ax_pull.twiny()
        self._setup_axes(ax_pull, ax_impact)

        n = len(data)
        handles = {}
        handles.update(self._draw_impacts(
            ax_impact, data,
            show_prefit=show_prefit, show_postfit=show_postfit,
            correlation=correlation, onesided=onesided, relative=relative,
            height=height, spacing=spacing,
        ))
        centralize_axis(ax_impact, 'x')
        if shade:
            shade_styles = self.get_target_styles('shade')
            draw_hatches(ax_impact, n, height=height, **shade_styles)
        handles.update(self._draw_pulls(
            ax_pull, data, height=height, show_sigma=show_sigma,
        ))
        if sigma_bands:
            self._draw_sigma_bands(ax_pull, n, height=height)
        if sigma_lines:
            self._draw_sigma_lines(ax_pull, n, height=height)
        self._draw_np_labels(ax_impact, data, padding=padding, height=height)

        self.update_legend_handles(handles)
        self.finalize()
        if pristine_label is not None:
            self._artists['analysis_label'] = pristine_label

        label_values = {'poi': display_poi}
        self.draw_axis_labels(
            ax_pull,
            xlabel=self.get_target_label('xlabel', values=label_values),
        )
        ax_pull.set_xlim((-theta_max, theta_max))
        impact_xlabel_target = 'relative' if relative else None
        self.draw_axis_labels(
            ax_impact,
            xlabel=self.get_target_label(
                'impact_xlabel', impact_xlabel_target, values=label_values
            ),
            combined_styles=self.get_target_styles(target='impact'),
        )
        # only the x ticks are formatted: the y axis carries no tick marks,
        # just the row labels ('y_axis' cannot sit in the styles entry, which
        # the frame splats alongside its own explicit y_axis argument)
        axis_styles = self.get_target_styles('axis')
        axis_styles.setdefault('y_axis', False)
        format_axis_ticks(ax_pull, **axis_styles)
        format_axis_ticks(ax_impact, **axis_styles)
        ax_impact.xaxis.set_ticks_position('top')

        if legend_order is not None:
            self.legend_order = list(legend_order)
        if self.config['draw_legend']:
            self.draw_legend(ax_pull)

        # hide the impact axis if no impacts are plotted
        if (not show_prefit) and (not show_postfit):
            ax_impact.set_xlabel("")
            ax_impact.get_xaxis().set_visible(False)
        return ax_pull, ax_impact

    def plot(
        self,
        theta_max: float = 2,
        padding: int = 7,
        height: float = 1.0,
        spacing: float = 0.0,
        display_poi: str = r'$\mu$',
        formats: Union[str, Iterable[str]] = ('pdf',),
        n_rank: Optional[int] = None,
        rank_per_plot: int = 20,
        threshold: float = 0,
        outdir: str = "ranking_plots",
        outname: str = 'ranking',
    ) -> list[tuple[Axes, Axes]]:
        """
        Draw the full ranking, paged into one figure per `rank_per_plot`
        rows, and save each page in the requested output formats.

        The display toggles and the output policy (``ranking``,
        ``combine_pdf``, ``fix_axis_scale``) are set through the
        constructor's `config` options; the analysis label block is added
        through :meth:`~AbstractPlot.add_analysis_label` and adapted per
        page (the rank range, the row-height loc scaling).

        Parameters
        ----------
        formats : str or a collection of str, default ('pdf',)
            Output formats to save each page in (any format
            ``Figure.savefig`` supports); PDF pages are combined into a
            single file while the ``combine_pdf`` config option is on.
        n_rank : int, optional
            Total number of ranked rows to draw (default: all).
        rank_per_plot : int, default 20
            Number of rows per page.
        threshold : float, default 0
            Drop rows whose total postfit impact is below this value.
        outdir : str, default "ranking_plots"
            Output directory.
        outname : str, default 'ranking'
            Output file name prefix.

        Other parameters are documented in :meth:`draw`.

        Returns
        -------
        list of (Axes, Axes)
            One (pull axis, impact axis) pair per page, as returned by
            :meth:`draw`. Saved pages are detached from the pyplot
            registry: they stay fully usable (inspection, ``savefig``)
            through the returned axes, but do not accumulate as open
            figures.
        """
        if self.data is None:
            raise ValueError("no data to process")
        if isinstance(formats, str):
            formats = (formats,)
        formats = {fmt.lower().lstrip('.') for fmt in formats}
        processed_data = self.get_processed_data(
            self.data, num=n_rank, threshold=threshold,
            ranking=self.config['ranking'],
        )
        num_data = len(processed_data)
        if not num_data:
            self.stdout.info("No data passing threshold. Skipped.")
            return []
        n_plot = ceildiv(num_data, rank_per_plot)
        if not os.path.exists(outdir):
            os.makedirs(outdir)
        write_combined_pdf = self.config['combine_pdf'] and ('pdf' in formats)
        page_formats = sorted(formats - {'pdf'} if write_combined_pdf else formats)
        if write_combined_pdf:
            pdf_name = os.path.join(outdir, f'{outname}_rank_{1:04d}_to_{num_data:04d}.pdf')
            pdf_pages = PdfPages(pdf_name)
        fix_axis_scale = self.config['fix_axis_scale']
        dpi = self.get_target_styles('figure').get('dpi')
        nominal_xlim = None
        pages: list[tuple[Axes, Axes]] = []
        for i in range(n_plot):
            start, end = rank_per_plot * i, rank_per_plot * (i + 1)
            data_slice = processed_data[::-1][start:end][::-1]
            ax_pull, ax_impact = self.draw(
                data_slice,
                theta_max=theta_max, padding=padding, height=height,
                spacing=spacing, display_poi=display_poi,
                rank_start=start + 1,
            )
            pages.append((ax_pull, ax_impact))
            fig = self.figure
            if fix_axis_scale:
                if nominal_xlim is None:
                    nominal_xlim = ax_impact.get_xlim()
                else:
                    ax_impact.set_xlim(nominal_xlim)
            base_name = os.path.join(
                outdir, f'{outname}_rank_{start + 1:04d}_to_{start + len(data_slice):04d}'
            )
            for fmt in page_formats:
                fig.savefig(f'{base_name}.{fmt}', dpi=dpi, bbox_inches='tight')
                self.stdout.info(f'Saved ranking plot as {base_name}.{fmt}')
            if write_combined_pdf:
                pdf_pages.savefig(fig, bbox_inches='tight')
            # detach the saved page from the pyplot registry: the returned
            # axes keep it alive and usable, and pages stop accumulating as
            # open figures
            plt.close(fig)
        if write_combined_pdf:
            self.stdout.info(f'Saved ranking plot as {pdf_name}')
            pdf_pages.close()
        return pages
