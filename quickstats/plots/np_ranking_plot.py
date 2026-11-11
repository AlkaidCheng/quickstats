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
from quickstats.plots.layout import AxesLayout
from quickstats.plots.template import (
    centralize_axis,
    draw_hatches,
)


class NPRankingPlot(AbstractPlot):
    """
    Plot nuisance parameter pulls and their prefit/postfit impact ranking.

    Each nuisance parameter occupies one row: its pull (and one-standard-
    deviation error) is drawn on the bottom axis, and its impact on the POI
    as horizontal bars on a twin top axis. :meth:`draw` renders one page,
    selected as a rank range over the loaded rows; :meth:`plot` paginates
    the full ranking and saves every page. Each page sizes itself: the
    figure height follows the row count, the left margin widens to hold
    the NP names, and the top and bottom margins grow to hold the axis
    labels (the ``row_height`` and ``autosize`` config options), so a
    page is saved exactly as drawn.

    The standard styling targets are ``pull``, ``one_sigma``, ``prefit_1``,
    ``prefit_2``, ``postfit_1`` and ``postfit_2``, where ``_1``/``_2`` mean
    correlated/anticorrelated impact when ``correlation`` is on and the
    +1/-1 sigma variations otherwise; they are registered in the naming
    ledger under the ``'target'`` role. Their styles resolve from the
    ``'<target>.<artist>'`` styles keys and their legend labels from
    ``label_map`` (with ``'sigma.<target>'`` entries used when
    ``correlation`` is off); colors resolve from ``color_map`` except for
    the outline-only prefit bars, whose visible color is their styles
    ``edgecolor``. The two x-axes are distinct styling domains: axis-side
    styles (``xtick_params``, ``ytick_params``, ``xlabel``, ``axis``,
    ``xtick``) resolve under ``'pull_axis'`` for the bottom (pull) axis and
    ``'impact_axis'`` for the top (impact) axis, falling back to the base
    entries.

    An analysis label set through
    :meth:`~AbstractPlot.set_analysis_label` is adapted to each page: the
    rank range is appended to its extra text while the ``ranking_label``
    config option is on, and with ``transform_y='data'`` its ``loc[1]`` is
    in row heights.

    Parameters
    ----------
    data : pandas.DataFrame or str, optional
        The pull results: either a DataFrame in the standard form (the
        columns :meth:`extract_data` documents), or the path to a directory
        holding the per-NP pull result JSON files, read by
        :meth:`extract_data`.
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
        ``'sigma.'``-prefixed keys otherwise; the rank label template is
        the ``ranking`` key. The axis labels default from the
        ``pull_xlabel``, ``absolute_impact_xlabel`` and
        ``relative_impact_xlabel`` entries (``%(poi)s`` filled with the
        drawn POI), overridable per draw through the `pull_xlabel` and
        `impact_xlabel` options.
    styles : dict, optional
        Global style overrides (e.g. ``{'figure': {'dpi': 150}}``). The
        figure height is a seed the page layout replaces (see the
        ``row_height`` config option); the width is kept.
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
        the first page on all pages; ``output_basename`` is the
        ``str.format`` template of each saved page's file basename
        (fields ``outname``, ``rank_start``, ``rank_end``), the
        combined PDF filling it with the full rank range;
        ``row_height`` (0.4) sizes each page so every row measures this
        many inches — ``'auto'`` instead makes every row
        ``row_height_leading`` (1.2) times the height of the tallest NP
        name, so the names keep some breathing room, and ``None`` keeps
        the figure height of the ``figure`` style; ``autosize_row_labels``
        (True) widens the left margin to fit the NP names — the margin
        may claim up to ``row_label_max_width`` (0.0) of the figure
        width, a fraction between 0 and 1, from the plotting area,
        leaving ``min_axes_width`` (1.0) inches of axes, and past that
        the figure grows leftward, so the default keeps the axes width
        and grows the figure; the shared ``autofit_labels`` option
        (True) grows the margins to fit the axis titles and tick labels,
        keeping ``margin_pad`` (0.0) extra inches of clearance.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, optional
        Logging verbosity level.
    """

    DATA_FORMAT = DataFormat.SINGLE

    STYLES = {
        'figure': {
            'figsize': (8, 4),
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
        'impact_axis': {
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
        'ranking': 'Rank %(rank_start)d to %(rank_end)d',
        'pull_xlabel': r'$(\hat{\theta}-\theta_0)/\Delta\theta$',
        'absolute_impact_xlabel': r'$\Delta$ %(poi)s',
        'relative_impact_xlabel': r'$\Delta$ %(poi)s/%(poi)s',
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
        'output_basename': '{outname}_rank_{rank_start:04d}_to_{rank_end:04d}',
        'row_height': 0.4,
        'row_height_leading': 1.2,
        'autosize_row_labels': True,
        'row_label_max_width': 0.0,
        'min_axes_width': 1.0,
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

    # the class's own grammar words: the 'sigma.' label/style domain, the
    # 'ranking' label key, and the two axis styling domains
    RESERVED_NAMES = frozenset({
        'sigma', 'ranking', 'pull_axis', 'impact_axis',
    })

    # the columns every pull-result frame carries (see extract_data)
    REQUIRED_COLUMNS = (
        'nuis_label', 'nuis_val', 'nuis_up', 'nuis_down', 'nuis_prefit',
    )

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
        figure_index: Optional[int] = None,
        verbosity: Optional[Union[int, str]] = None,
    ):
        super().__init__(
            template=template,
            color_map=color_map,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            config=config,
            figure_index=figure_index,
            verbosity=verbosity if verbosity is not None else 'INFO',
        )
        # the standard targets are registered before the data loads; the poi
        # keyword rides along to parse_data for a directory source
        for name in ('pull', 'one_sigma', 'prefit_1', 'prefit_2',
                     'postfit_1', 'postfit_2', '1sigma', '2sigma'):
            self._register_name(name, 'target')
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
    def extract_data(
        self,
        input_dir: str,
        poi: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Read a directory of per-NP pull result JSON files (the output of
        ``run_pulls``) into the standard frame.

        Parameters
        ----------
        input_dir : str
            The directory holding one pull result JSON file per nuisance
            parameter.
        poi : str, optional
            Parameter of interest whose impacts are extracted; without it
            the frame carries the pull columns only.

        Returns
        -------
        pandas.DataFrame
            One row per nuisance parameter, files in name order. The pull
            columns: ``nuis_label`` (the parameter name), ``nuis_val`` (the
            pull), ``nuis_up`` / ``nuis_down`` (its postfit uncertainties)
            and ``nuis_prefit`` (the prefit uncertainty, identically 1),
            all in prefit-uncertainty units. With `poi`, the impact
            columns: ``poi_hat`` (the fitted POI value),
            ``impact_prefit_up`` / ``impact_prefit_down`` /
            ``impact_postfit_up`` / ``impact_postfit_down`` (the POI shifts
            under the parameter variations) and ``impact_prefit_total`` /
            ``impact_postfit_total`` (the summed absolute shifts, ranking
            the rows).

        Raises
        ------
        FileNotFoundError
            If `input_dir` does not exist.
        ValueError
            If `input_dir` is not a directory, holds no JSON files, or
            holds one that is not a pull result; also if a file carries no
            impact for `poi`.
        """
        if not os.path.exists(input_dir):
            raise FileNotFoundError(f'input directory {input_dir} does not exist')
        if not os.path.isdir(input_dir):
            raise ValueError(f'{input_dir} is not a directory')
        input_files = sorted(glob.glob(os.path.join(input_dir, "*.json")))
        if not input_files:
            raise ValueError(
                f'no pull result files (*.json) found in {input_dir}'
            )
        pull_results = []
        for input_file in input_files:
            try:
                pull_results.append(self._extract_pull_result(input_file, poi))
            except (KeyError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f'{input_file} is not a pull result file ({exc})'
                ) from exc
        df = pd.DataFrame(pull_results)
        if poi:
            df['impact_postfit_up']   -= df['poi_hat']
            df['impact_postfit_down'] -= df['poi_hat']
            df['impact_prefit_up']    -= df['poi_hat']
            df['impact_prefit_down']  -= df['poi_hat']
            df['impact_postfit_total'] = abs(df['impact_postfit_up']) + abs(df['impact_postfit_down'])
            df['impact_prefit_total']  = abs(df['impact_prefit_up']) + abs(df['impact_prefit_down'])
        return df

    def parse_data(
        self,
        data: Union[pd.DataFrame, str, os.PathLike],
        poi: Optional[str] = None,
    ) -> pd.DataFrame:
        """Read a pulls directory into the standard frame with
        :meth:`extract_data`, and take that frame (or anything a frame is
        built from) as given; `poi` applies to directory sources only."""
        if isinstance(data, (str, os.PathLike)):
            data = self.extract_data(data, poi=poi)
        return super().parse_data(data)

    @classmethod
    def parse_dataset(cls, data: Any) -> pd.DataFrame:
        """Read the pull results as a DataFrame carrying the standard
        columns (see :meth:`extract_data`), deriving a missing
        ``impact_<type>_total`` from the up/down impact columns."""
        df = as_dataframe(data)
        missing = [
            column for column in cls.REQUIRED_COLUMNS
            if column not in df.columns
        ]
        if missing:
            raise ValueError(
                f"pull results are missing the column(s) "
                f"{', '.join(missing)}; the standard frame carries "
                f"{', '.join(cls.REQUIRED_COLUMNS)} (see extract_data)"
            )
        derived = {}
        for impact_type in ('prefit', 'postfit'):
            up, down, total = (
                f'impact_{impact_type}_{part}'
                for part in ('up', 'down', 'total')
            )
            if (up in df.columns) and (down in df.columns) and (
                total not in df.columns
            ):
                derived[total] = abs(df[up]) + abs(df[down])
        if derived:
            df = df.copy()
            for column, values in derived.items():
                df[column] = values
        return df

    def _ranked_rows(self, threshold: Optional[float] = None) -> pd.DataFrame:
        """The loaded rows in rank order (rank 1 first): sorted by total
        postfit impact, largest first, while the ``ranking`` config option
        is on, with rows whose total postfit impact is below `threshold`
        dropped. Without impact columns the rows keep their data order."""
        if self.data is None:
            raise ValueError('no data to draw')
        rows = self.data
        if 'impact_postfit_total' in rows.columns:
            if self.get_target_config('ranking'):
                rows = rows.sort_values('impact_postfit_total', ascending=False)
            if threshold is not None:
                rows = rows[rows['impact_postfit_total'] >= threshold]
        return rows.copy()

    def _setup_axes(self, ax_pull: Axes, ax_impact: Axes) -> None:
        """Layer the pull axis over the impact axis and apply the tick
        parameter styles, each axis resolving its own styling domain."""
        ax_impact.set_zorder(ax_pull.get_zorder() - 1)
        ax_pull.patch.set_visible(False)
        ytick_params = self.get_target_styles('ytick_params', target='pull_axis')
        ax_pull.tick_params(axis='y', **ytick_params)
        pull_xtick_params = self.get_target_styles('xtick_params', target='pull_axis')
        ax_pull.tick_params(axis='x', **pull_xtick_params)
        impact_xtick_params = self.get_target_styles('xtick_params', target='impact_axis')
        ax_impact.tick_params(axis='x', **impact_xtick_params)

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
                target = key if correlation else self.styles.join('sigma', key)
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
        yticklabel_styles = self.get_target_styles('yticklabel')
        yticklabel_styles['labels'] = y_ticks_label
        ax.set_yticklabels(**yticklabel_styles)
        ax.set_ylim((-padding * height, n * height + height / 2))

    def _apply_page_layout(
        self,
        ax_pull: Axes,
        ax_impact: Axes,
        n_rows: int,
        padding: int,
    ) -> None:
        """Size the page from its rows and fit the labels inside the
        figure.

        Applies the layout config options, documented on the
        constructor's `config` parameter: the axes is sized so every row
        measures ``row_height`` inches — the page's y-span counting the
        data rows, the `padding` rows below and the half row of headroom
        above — then the left margin widens to hold the NP names and the
        remaining margins grow to hold the axis titles and tick labels
        (:meth:`~AbstractPlot.fit_axis_labels`, once per axis). Nothing on the page is left clipped, so a save needs no
        bounding-box cropping.

        Parameters
        ----------
        ax_pull : matplotlib.axes.Axes
            The bottom (pull) axis, which owns the layout; the impact
            axis is its twin and follows every position change.
        ax_impact : matplotlib.axes.Axes
            The top (impact) axis, whose title and tick labels the top
            margin must hold; skipped when the axis is hidden.
        n_rows : int
            Number of data rows on the page.
        padding : int
            Number of empty rows kept below the plot for the analysis
            label and legend.
        """
        layout = AxesLayout(ax_pull)
        row_height = self.get_target_config('row_height')
        span = n_rows + padding + 0.5
        if isinstance(row_height, str):
            if row_height != 'auto':
                raise ValueError(
                    f"config option 'row_height' must be a number, "
                    f"'auto' or None; got {row_height!r}"
                )
            layout.set_row_height(
                span,
                leading=float(self.get_target_config('row_height_leading')),
                grow_only=False,
            )
        elif row_height is not None:
            layout.set_row_height(
                span, height=float(row_height), grow_only=False,
            )
        pad = self._label_margin_pad()
        if self.get_target_config('autosize_row_labels'):
            cap = float(self.get_target_config('row_label_max_width'))
            if not np.isfinite(cap) or not 0.0 <= cap <= 1.0:
                raise ValueError(
                    f"config option 'row_label_max_width' must be a "
                    f"finite fraction of the figure width, between 0 "
                    f"and 1; got {cap!r}"
                )
            min_axes = float(self.get_target_config('min_axes_width'))
            if not np.isfinite(min_axes) or min_axes <= 0:
                raise ValueError(
                    f"config option 'min_axes_width' must be a positive "
                    f"number of inches; got {min_axes!r}"
                )
            layout.fit_ticklabels(
                'left',
                pad=pad,
                max_margin=cap * ax_pull.figure.get_size_inches()[0],
                min_axes=min_axes,
            )
        self.fit_axis_labels(ax_pull)
        self.fit_axis_labels(ax_impact)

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
        rank_start: int = 1,
        rank_end: Optional[int] = None,
        threshold: Optional[float] = None,
        theta_max: float = 2,
        padding: int = 7,
        height: float = 1.0,
        spacing: float = 0.0,
        display_poi: str = r'$\mu$',
        pull_xlabel: Optional[str] = None,
        impact_xlabel: Optional[str] = None,
        title: Optional[str] = None,
        legend_order: Optional[list[str]] = None,
    ) -> tuple[Axes, Axes]:
        r"""
        Draw one page of the ranking plot: the rows ranked `rank_start`
        through `rank_end`.

        Ranks are 1-based over the loaded rows, sorted by total postfit
        impact (largest first) while the ``ranking`` config option is on;
        the default range draws every row on one page. :meth:`plot` drives
        this per page and writes the output files; call this directly to
        draw onto a figure. The display toggles (impacts, bands, shading,
        correlation mode, the rank label) are set through the
        constructor's `config` options. The finished page is laid out in
        inches: the figure height follows the number of rows and the
        margins fit the NP names and the axis labels (the ``row_height``
        and ``autosize`` config options).

        Parameters
        ----------
        rank_start : int, default 1
            Rank of the topmost row.
        rank_end : int, optional
            Rank of the bottommost row (inclusive); clamped to the last
            rank, which is also the default.
        threshold : float, optional
            Drop rows whose total postfit impact is below this value,
            before ranks are assigned.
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
        pull_xlabel : str, optional
            Label of the pull axis; defaults to the ``pull_xlabel``
            label-map entry.
        impact_xlabel : str, optional
            Label of the impact axis; a ``%(poi)s`` placeholder is filled
            with `display_poi`. Defaults to the ``absolute_impact_xlabel``
            label-map entry, or ``relative_impact_xlabel`` in
            relative-impact mode.
        title : str, optional
            Title of the plot, drawn with the ``title`` styles entry.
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
        if rank_start < 1:
            raise ValueError(f'rank_start must be at least 1, got {rank_start}')
        if (rank_end is not None) and (rank_end < rank_start):
            raise ValueError(
                f'rank_end ({rank_end}) must not precede rank_start '
                f'({rank_start})'
            )
        ranked = self._ranked_rows(threshold=threshold)
        last_rank = len(ranked)
        if not last_rank:
            raise ValueError(
                'no rows to draw' if threshold is None
                else 'no rows to draw above the threshold'
            )
        if rank_start > last_rank:
            raise ValueError(
                f'rank_start ({rank_start}) is beyond the last rank '
                f'({last_rank})'
            )
        if rank_end is None:
            rank_end = last_rank
        rank_end = min(rank_end, last_rank)
        # the page's rows, bottom row (last rank) first
        data = ranked.iloc[rank_start - 1:rank_end].iloc[::-1]
        show_sigma = self.get_target_config('show_sigma')
        sigma_bands = self.get_target_config('sigma_bands')
        sigma_lines = self.get_target_config('sigma_lines')
        shade = self.get_target_config('shade')
        correlation = self.get_target_config('correlation')
        onesided = self.get_target_config('onesided')
        relative = self.get_target_config('relative')
        ranking_label = self.get_target_config('ranking_label')
        # an impact type is drawn only when configured and present in the data
        show_prefit = (self.get_target_config('show_prefit')
                       and ('impact_prefit_up' in data.columns))
        show_postfit = (self.get_target_config('show_postfit')
                        and ('impact_postfit_up' in data.columns))
        if sigma_bands:
            shade, show_prefit, show_postfit = False, False, False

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
        # the analysis label draws from a copy adapted to the page (the rank
        # range, the row-height loc scaling); the set label is restored after
        # the draw so the next page adapts it afresh
        label = self.artists.get('analysis_label')
        if label is None:
            self.finalize()
        else:
            axis_index = self.artist_axis_indices.get('analysis_label', 0)
            page_label = self._adapt_analysis_label(
                label,
                n_rows=n,
                height=height,
                padding=padding,
                rank_start=rank_start,
                rank_end=rank_end,
                ranking_label=ranking_label,
            )
            self.add_artist(page_label, name='analysis_label',
                            axis_index=axis_index, overwrite=True)
            try:
                self.finalize()
            finally:
                self.add_artist(label, name='analysis_label',
                                axis_index=axis_index, overwrite=True)

        label_values = {'poi': display_poi}
        if pull_xlabel is None:
            pull_xlabel = self.get_target_label('pull_xlabel', values=label_values)
        else:
            pull_xlabel = self._fill_label_templates(pull_xlabel, values=label_values)
        impact_label_key = (
            'relative_impact_xlabel' if relative else 'absolute_impact_xlabel'
        )
        if impact_xlabel is None:
            impact_xlabel = self.get_target_label(impact_label_key, values=label_values)
        else:
            impact_xlabel = self._fill_label_templates(impact_xlabel, values=label_values)
        # only the x ticks are formatted: the y axis carries no tick marks,
        # just the row labels ('y_axis' cannot sit in the styles entry, which
        # the frame splats alongside its own explicit y_axis argument); the
        # page layout below fits the labels once the rows are sized
        x_ticks_only = {'axis': {'y_axis': False}}
        self.draw_axis_components(
            ax_pull,
            xlabel=pull_xlabel,
            xlim=(-theta_max, theta_max),
            title=title,
            combined_styles=self.get_target_styles(target='pull_axis'),
            styles_overrides=x_ticks_only,
            fit_labels=False,
        )
        self.draw_axis_components(
            ax_impact,
            xlabel=impact_xlabel,
            combined_styles=self.get_target_styles(target='impact_axis'),
            styles_overrides=x_ticks_only,
            fit_labels=False,
        )
        ax_impact.xaxis.set_ticks_position('top')

        if legend_order is not None:
            self.legend_order = list(legend_order)
        if self.get_target_config('draw_legend'):
            self.draw_legend(ax_pull)

        # hide the impact axis if no impacts are plotted
        if (not show_prefit) and (not show_postfit):
            ax_impact.set_xlabel("")
            ax_impact.get_xaxis().set_visible(False)
        self._apply_page_layout(
            ax_pull, ax_impact, n_rows=len(data), padding=padding,
        )
        return ax_pull, ax_impact

    def plot(
        self,
        theta_max: float = 2,
        padding: int = 7,
        height: float = 1.0,
        spacing: float = 0.0,
        display_poi: str = r'$\mu$',
        pull_xlabel: Optional[str] = None,
        impact_xlabel: Optional[str] = None,
        formats: Union[str, Iterable[str]] = ('pdf',),
        n_rank: Optional[int] = None,
        rank_per_plot: int = 20,
        threshold: float = 0,
        outdir: str = "ranking_plots",
        outname: str = 'ranking',
    ) -> list[tuple[Axes, Axes]]:
        r"""
        Draw the full ranking, paged into one figure per `rank_per_plot`
        rows, and save each page in the requested output formats.

        Each page is one :meth:`draw` call over its rank range. The display
        toggles and the output policy (``ranking``, ``combine_pdf``,
        ``fix_axis_scale``) are set through the constructor's `config`
        options; the analysis label block is set through
        :meth:`~AbstractPlot.set_analysis_label` and adapted per page (the
        rank range, the row-height loc scaling).

        Parameters
        ----------
        theta_max : float, default 2
            Half-range of the pull axis.
        padding : int, default 7
            Number of empty rows kept below the plot for the analysis label
            and legend.
        height : float, default 1.0
            Row height in y data units.
        spacing : float, default 0.0
            Vertical gap between impact bars; must be non-negative and
            smaller than `height`.
        display_poi : str, default ``r'$\mu$'``
            POI text filled into the ``%(poi)s`` label placeholders.
        pull_xlabel : str, optional
            Label of the pull axis; defaults to the ``pull_xlabel``
            label-map entry.
        impact_xlabel : str, optional
            Label of the impact axis; a ``%(poi)s`` placeholder is filled
            with `display_poi`. Defaults to the ``absolute_impact_xlabel``
            label-map entry, or ``relative_impact_xlabel`` in
            relative-impact mode.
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

        Returns
        -------
        list of (Axes, Axes)
            One (pull axis, impact axis) pair per page, as returned by
            :meth:`draw`. Saved pages are detached from the pyplot
            registry: they stay fully usable (inspection, ``savefig``)
            through the returned axes, but do not accumulate as open
            figures.
        """
        if isinstance(formats, str):
            formats = (formats,)
        formats = {fmt.lower().lstrip('.') for fmt in formats}
        num_data = len(self._ranked_rows(threshold=threshold))
        if n_rank is not None:
            num_data = min(num_data, n_rank)
        if not num_data:
            self.stdout.info("No data passing threshold. Skipped.")
            return []
        n_plot = ceildiv(num_data, rank_per_plot)
        if not os.path.exists(outdir):
            os.makedirs(outdir)
        write_combined_pdf = self.get_target_config('combine_pdf') and ('pdf' in formats)
        page_formats = sorted(formats - {'pdf'} if write_combined_pdf else formats)
        basename_format = self.get_target_config('output_basename')
        if write_combined_pdf:
            pdf_name = os.path.join(
                outdir,
                basename_format.format(outname=outname, rank_start=1,
                                       rank_end=num_data) + '.pdf'
            )
            pdf_pages = PdfPages(pdf_name)
        fix_axis_scale = self.get_target_config('fix_axis_scale')
        dpi = self.get_target_styles('figure').get('dpi')
        nominal_xlim = None
        pages: list[tuple[Axes, Axes]] = []
        for i in range(n_plot):
            start = rank_per_plot * i + 1
            end = min(rank_per_plot * (i + 1), num_data)
            ax_pull, ax_impact = self.draw(
                start, end, threshold=threshold,
                theta_max=theta_max, padding=padding, height=height,
                spacing=spacing, display_poi=display_poi,
                pull_xlabel=pull_xlabel, impact_xlabel=impact_xlabel,
            )
            pages.append((ax_pull, ax_impact))
            fig = self.figure
            if fix_axis_scale:
                if nominal_xlim is None:
                    nominal_xlim = ax_impact.get_xlim()
                else:
                    ax_impact.set_xlim(nominal_xlim)
            base_name = os.path.join(
                outdir,
                basename_format.format(outname=outname, rank_start=start,
                                       rank_end=end)
            )
            for fmt in page_formats:
                fig.savefig(f'{base_name}.{fmt}', dpi=dpi)
                self.stdout.info(f'Saved ranking plot as {base_name}.{fmt}')
            if write_combined_pdf:
                pdf_pages.savefig(fig)
            # detach the saved page from the pyplot registry: the returned
            # axes keep it alive and usable, and pages stop accumulating as
            # open figures
            plt.close(fig)
        if write_combined_pdf:
            self.stdout.info(f'Saved ranking plot as {pdf_name}')
            pdf_pages.close()
        return pages
