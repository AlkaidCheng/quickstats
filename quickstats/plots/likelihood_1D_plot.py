from __future__ import annotations

from typing import Optional, Union, Any

import pandas as pd
import numpy as np

from quickstats.core import mappings as mp
from quickstats.maths.interpolation import get_intervals
from .general_1D_plot import General1DPlot
from .likelihood_mixin import LikelihoodMixin
from .template import create_transform
from .colors import ColorType, ColormapType

class Likelihood1DPlot(LikelihoodMixin, General1DPlot):
    """
    Class for plotting 1D likelihood scans with confidence levels.
    """

    DOF: int = 1
    COLOR_CYCLE: str = "atlas_hdbs"

    STYLES: dict[str, Any] = {
        'plot': {
            'marker': 'none'
        },
        'annotate': {
            'fontsize': 20
        },
        'text': {
            'fontsize': 20
        },
        'level_line': {
            'color': 'gray',
            'linestyle': '--'
        },
        'level_text': {
            'x': 0.98,
            'ha': 'right',
            'color': 'gray'
        },
        'level_interval': {
            'loc': (0.2, 0.4),
            'dy': 0.05,
            'decimal_place': 2
        }
    }

    LABEL_MAP = {
        'confidence_level': '%(level_percent).0f%% CL',
        'sigma_level': r'%(level).0g $\sigma$',
        # the per-level interval annotation and its optional heading; the
        # template syntax is documented in docs/plotting/label-templates.md
        'interval_text': r'%(level_label)s: %(xlabel)s$\in %(intervals)s$',
        'interval_main_text': None,
    }

    CONFIG = {
        'level_key': {
            'confidence_level': '{level_str}_CL',
            'sigma_level': '{level_str}_sigma',
        }
    }

    def __init__(
        self,
        data: Union[pd.DataFrame, dict[str, pd.DataFrame]],
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = None,
        color_cycle_map: Optional[dict[str, ColormapType]] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, dict[str, Any]]] = None,
        analysis_label_options: Optional[dict[str, Any]] = None,
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        template: Optional[Union[dict[str, Any], str]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = 'INFO'
    ) -> None:
        """
        Initialize Likelihood1DPlot.

        Parameters
        ----------
        data : pandas.DataFrame or dict of (str, pandas.DataFrame)
            Likelihood scan data. Either a single DataFrame or a dictionary
            mapping target names to DataFrames.
        color_map : dict, optional
            Color overrides by target name.
        color_cycle : ColormapType, optional
            Color cycle for automatic color assignment.
        color_cycle_map : dict, optional
            Per-target color-cycle overrides, replacing the color cycle
            for the targets they address.
        label_map : dict, optional
            Mapping of targets to display labels.
        styles : dict or str, optional
            Global style overrides.
        styles_map : dict, optional
            Per-domain style overrides, merged over `styles`.
        analysis_label_options : dict or str, optional
            Options for analysis-label rendering.
        config : dict, optional
            Plot configuration overrides. See
            :attr:`Likelihood1DPlot.CONFIG`.
        config_map : dict, optional
            Per-domain configuration overrides.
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
        self.intervals: dict[str, list[tuple[float, float]]] = {}
        self.intervals_map: dict[Optional[str], dict[str, list[tuple[float, float]]]] = {}
        super().__init__(
            data=data,
            color_map=color_map,
            color_cycle=color_cycle,
            color_cycle_map=color_cycle_map,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            analysis_label_options=analysis_label_options,
            config=config,
            config_map=config_map,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity
        )

    def reset_metadata(self) -> None:
        """Reset plot metadata."""
        super().reset_metadata()
        self.intervals.clear()
        self.intervals_map.clear()

    def get_bestfit(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """Find the best fit point (minimum of likelihood)."""
        bestfit_idx = np.argmin(y)
        return x[bestfit_idx], y[bestfit_idx]

    def get_intervals(self, x:np.ndarray, y:np.ndarray,
                      level_specs: Optional[list[dict[str, Any]]] = None):
        if not level_specs:
            return
        intervals = {}
        for key, spec in level_specs.items():
            intervals[key] = get_intervals(x, y, spec['chi2'])
        return intervals

    def draw_level_lines(
        self,
        ax: Any,
        level_specs: Optional[dict[str, dict[str, Any]]] = None
    ) -> None:
        """Draw horizontal lines indicating confidence/sigma levels."""
        if not level_specs:
            return

        # the level entries carry only the level-specific overrides on top of
        # the base 'line' / 'text' artist entries
        line_styles = mp.concat(
            (self.get_target_styles('line'), self.get_target_styles('level_line')),
            copy=True
        )
        text_styles = mp.concat(
            (self.get_target_styles('text'), self.get_target_styles('level_text')),
            copy=True
        )

        x_pos = text_styles.get('x', 0.98)
        text_styles.setdefault('va', 'bottom' if (0 < x_pos < 1) else 'center')
        transform = create_transform(transform_x="axis", transform_y="data")
        line_styles.setdefault('zorder', 0)
        line_styles['transform'] = transform
        text_styles['transform'] = transform

        for spec in level_specs.values():
            ax.hlines(spec['chi2'], xmin=0, xmax=1, **line_styles)
            ax.text(y=spec['chi2'], s=spec['label'], **text_styles)

    def draw_level_intervals(
        self,
        ax: Any,
        x: np.ndarray,
        y: np.ndarray,
        xlabel: str = "",
        level_specs: Optional[dict[str, dict[str, Any]]] = None,
        domain: Optional[str] = None
    ) -> None:
        """Draw confidence/sigma interval annotations."""
        if not level_specs:
            return

        # stored per target, so a multi-target draw retains every target's
        # intervals; `intervals` keeps the plain accessor for the
        # single-target case (the last-drawn target's intervals)
        target_intervals = self.get_intervals(x, y, level_specs)
        self.intervals = target_intervals
        self.intervals_map[domain] = target_intervals
        # do not draw when no intervals available
        if all(not len(intervals) for intervals in target_intervals.values()):
            return

        styles = self.get_target_styles('level_interval', domain)

        # the interval texts are positioned in axes fractions by construction
        annotate_styles = self.get_target_styles('annotate', domain)
        annotate_styles['xycoords'] = 'axes fraction'

        main_text = self.get_target_label('interval_main_text', domain)
        if main_text:
            ax.annotate(main_text, styles['loc'], **annotate_styles)

        for i, (key, spec) in enumerate(level_specs.items()):
            intervals = target_intervals.get(key)
            if not len(intervals):
                continue

            interval_str = self._format_intervals(intervals, styles['decimal_place'])
            text = self.get_target_label(
                'interval_text', domain,
                values={'level_label': spec['label'], 'xlabel': xlabel,
                        'intervals': interval_str})

            y_pos = styles['loc'][1] - (i + 1) * styles['dy']
            ax.annotate(text, (styles['loc'][0], y_pos), **annotate_styles)

    @staticmethod
    def _format_intervals(intervals: list[tuple[float, float]], dp: int) -> str:
        """Format intervals for display."""
        parts = [f"[{lo:.{dp}f}, {hi:.{dp}f}]" for lo, hi in intervals]
        return r" \cup ".join(parts).replace('-inf', 'N.A.').replace('inf', 'N.A.')

    def draw(
        self,
        xattrib: str,
        yattrib: str = 'qmu',
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = r"$-2\Delta ln(L)$",
        title: Optional[str] = None,
        targets: Optional[list[str]] = None,
        ymin: float = 0,
        ymax: float = 7,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        draw_level_lines: bool = True,
        draw_level_intervals: bool = False,
        sigma_levels: Optional[tuple[float, ...]] = (1, 2),
        confidence_levels: Optional[tuple[float, ...]] = None
    ) -> Any:
        """
        Draw likelihood profile plot.

        Parameters
        ----------
        xattrib : str
            Column name for x values
        yattrib : str, default 'qmu'
            Column name for likelihood values
        xlabel : Optional[str]
            X-axis label
        ylabel : Optional[str], default ``'$-2\\Delta ln(L)$'``
            Y-axis label
        title : Optional[str], default None
            Title
        targets : Optional[List[str]]
            Targets to plot
        ymin, ymax : float
            Y-axis limits
        xmin, xmax : Optional[float]
            X-axis limits
        draw_level_lines : bool, default True
            Draw horizontal lines for confidence levels
        draw_level_intervals : bool, default False
            Draw confidence interval annotations
        sigma_levels : Optional[Tuple[float, ...]], default (1, 2)
            Sigma levels to indicate
        confidence_levels : Optional[Tuple[float, ...]]
            Confidence levels to indicate
        """

        targets = self.resolve_targets(targets)
        ax = super().draw(
            xattrib=xattrib,
            yattrib=yattrib,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            targets=targets,
            ymin=ymin,
            ymax=ymax,
            xmin=xmin,
            xmax=xmax
        )

        level_specs = self.get_level_specs(sigma_levels, confidence_levels)

        if draw_level_lines:
            self.draw_level_lines(ax, level_specs)

        if draw_level_intervals:
            for target in targets:
                data = self.data[target]
                self.draw_level_intervals(
                    ax,
                    data[xattrib].values,
                    data[yattrib].values,
                    xlabel=xlabel,
                    level_specs=level_specs,
                    domain=target
                )

        return ax
