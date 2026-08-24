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
    r"""
    Plot 1D likelihood scans: one curve of the test statistic against
    the scanned parameter per dataset, with horizontal lines marking
    the requested sigma or confidence levels and, optionally, an
    annotation of the allowed intervals where each curve stays below
    a level.

    Examples
    --------
    A parabolic scan of a signal strength, with the default 1- and
    2-sigma level lines::

        x = np.linspace(-2, 2, 81)
        df = pd.DataFrame({'mu': x, 'qmu': x ** 2})
        Likelihood1DPlot(df).draw('mu', xlabel=r'$\mu$')

    An observed and an expected scan overlaid, with the 68% and 95% CL
    intervals stated on the plot::

        df_obs = pd.DataFrame({'mu': x, 'qmu': (x - 0.2) ** 2})
        df_exp = pd.DataFrame({'mu': x, 'qmu': x ** 2})
        Likelihood1DPlot(
            {'obs': df_obs, 'exp': df_exp},
            label_map={'obs': 'Observed', 'exp': 'Expected'},
        ).draw('mu', sigma_levels=None, confidence_levels=(0.68, 0.95),
               draw_level_intervals=True)

    Restyled level lines, and a three-decimal interval annotation
    placed in the upper left::

        Likelihood1DPlot(
            df,
            styles={'level_line': {'color': 'black', 'linestyle': ':'}},
            label_map={'level_interval.interval': '[%(lo).3f, %(hi).3f]'},
            config={'level_interval': {'loc': (0.05, 0.9), 'dy': 0.06}},
        ).draw('mu', draw_level_intervals=True)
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
        }
    }

    LABEL_MAP = {
        'confidence_level': '%(level_percent).0f%% CL',
        'sigma_level': r'%(level).0g $\sigma$',
        # the per-level interval annotation and its optional heading; the
        # template syntax is documented in docs/plotting/label-templates.md
        'interval_text': r'%(level_label)s: %(xlabel)s$\in %(intervals)s$',
        'interval_main_text': None,
        # the components %(intervals)s is assembled from, under the
        # 'level_interval' domain so a data target can scope them (e.g.
        # '<target>.level_interval.interval'): one 'interval' entry per
        # allowed range, with the decimal precision part of the template,
        # joined by the 'separator' entry
        'level_interval.interval': '[%(lo).2f, %(hi).2f]',
        'level_interval.separator': r' \cup ',
    }

    CONFIG = {
        'level_key': {
            'confidence_level': '{level_str}_CL',
            'sigma_level': '{level_str}_sigma',
        },
        # placement of the interval annotations: 'loc' is the axes-fraction
        # position of the block (data-semantic arguments of ax.annotate, not
        # artist options) and 'dy' the vertical spacing between lines; the
        # text and its number formatting live in LABEL_MAP and the artist
        # options in the 'annotate' styles entry
        'level_interval': {
            'loc': (0.2, 0.4),
            'dy': 0.05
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
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        template: Optional[Union[dict[str, Any], str]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = 'INFO'
    ) -> None:
        r"""
        Initialize Likelihood1DPlot.

        Parameters
        ----------
        data : pandas.DataFrame or dict of (str, pandas.DataFrame)
            Likelihood scan data. Either a single DataFrame or a dictionary
            mapping dataset names to DataFrames.
        color_map : dict, optional
            Color overrides by dataset name.
        color_cycle : ColormapType, optional
            Color cycle for automatic color assignment.
        color_cycle_map : dict, optional
            Per-dataset color-cycle overrides, replacing the color cycle
            for the datasets they address.
        label_map : dict, optional
            Display label overrides by dataset name, plus the templates
            of the generated texts (the placeholder syntax is documented
            in docs/plotting/label-templates.md):

            - ``confidence_level`` / ``sigma_level``: the level-line
              texts (``'%(level_percent).0f%% CL'`` and
              ``'%(level).0g $\sigma$'`` by default).
            - ``interval_text``: one interval-annotation line per level,
              filled with the level label, the axis label and the
              formatted intervals.
            - ``interval_main_text``: an optional heading above the
              interval lines (none by default).
            - ``level_interval.interval``: one allowed range
              (``'[%(lo).2f, %(hi).2f]'`` by default, with the decimal
              precision part of the template);
              ``level_interval.separator`` joins multiple ranges. A
              dataset name may prefix these two to override them for
              that dataset alone (``'obs.level_interval.interval'``).
        styles : dict or str, optional
            Global style overrides.
        styles_map : dict, optional
            Per-dataset style overrides, merged over `styles`.
        config : dict, optional
            Plot configuration overrides. ``level_interval`` places the
            interval annotations: ``loc`` is the axes-fraction position
            of the block and ``dy`` the vertical spacing between lines.
        config_map : dict, optional
            Per-dataset configuration overrides.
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
                      level_specs: Optional[dict[str, dict[str, Any]]] = None
                      ) -> Optional[dict[str, np.ndarray]]:
        if not level_specs:
            return None
        intervals = {}
        for key, spec in level_specs.items():
            intervals[key] = get_intervals(x, y, spec['chi2'])
        return intervals

    def draw_level_lines(
        self,
        ax: Any,
        level_specs: Optional[dict[str, dict[str, Any]]] = None
    ) -> None:
        r"""Draw horizontal lines indicating confidence/sigma levels.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to draw on.
        level_specs : dict, optional
            The levels to draw, as built by :meth:`get_level_specs`: each
            entry maps a level key to its chi-square threshold and display
            label, e.g. ::

                {'1_sigma': {'chi2': 1.0, 'label': r'1 $\sigma$'},
                 '2_sigma': {'chi2': 4.0, 'label': r'2 $\sigma$'}}
        """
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
        r"""Draw confidence/sigma interval annotations.

        One line per level states the allowed ranges, under an optional
        heading. The text comes from the label map (``'interval_text'``,
        ``'interval_main_text'`` and the ``'level_interval'`` components,
        see :meth:`format_intervals`); the block placement from the
        ``'level_interval'`` config entry (``'loc'``, ``'dy'``); the artist
        options from the ``'annotate'`` styles entry.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to draw on.
        x, y : numpy.ndarray
            The scan points the intervals are extracted from.
        xlabel : str, optional
            The scanned variable's label, filled into the interval text.
        level_specs : dict, optional
            The levels to annotate, as built by :meth:`get_level_specs`:
            each entry maps a level key to its chi-square threshold and
            display label, e.g. ::

                {'1_sigma': {'chi2': 1.0, 'label': r'1 $\sigma$'},
                 '2_sigma': {'chi2': 4.0, 'label': r'2 $\sigma$'}}
        domain : str, optional
            The data target being annotated; scopes the config and label
            lookups.
        """
        if not level_specs:
            return

        # an absent axis label leaves the interval text without a variable
        # name rather than printing a literal 'None'
        if xlabel is None:
            xlabel = ''

        # stored per target, so a multi-target draw retains every target's
        # intervals; `intervals` keeps the plain accessor for the
        # single-target case (the last-drawn target's intervals)
        target_intervals = self.get_intervals(x, y, level_specs)
        self.intervals = target_intervals
        self.intervals_map[domain] = target_intervals
        # do not draw when no intervals available
        if all(not len(intervals) for intervals in target_intervals.values()):
            return

        # the global entry with any domain-scoped entry merged over it, so a
        # partial scoped override keeps the remaining options (with no scoped
        # entry both lookups return the global one)
        options = mp.concat(
            (self.get_target_config('level_interval'),
             self.get_target_config('level_interval', domain)),
            copy=True
        )

        # the interval texts are positioned in axes fractions by construction
        annotate_styles = self.get_target_styles('annotate', domain)
        annotate_styles['xycoords'] = 'axes fraction'

        main_text = self.get_target_label('interval_main_text', domain)
        if main_text:
            ax.annotate(main_text, options['loc'], **annotate_styles)

        for i, (key, spec) in enumerate(level_specs.items()):
            intervals = target_intervals.get(key)
            if not len(intervals):
                continue

            interval_str = self.format_intervals(intervals, domain)
            text = self.get_target_label(
                'interval_text', domain,
                values={'level_label': spec['label'], 'xlabel': xlabel,
                        'intervals': interval_str})

            y_pos = options['loc'][1] - (i + 1) * options['dy']
            ax.annotate(text, (options['loc'][0], y_pos), **annotate_styles)

    def format_intervals(
        self,
        intervals: list[tuple[float, float]],
        domain: Optional[str] = None
    ) -> str:
        """Format the allowed ranges of one level through the
        ``'level_interval'`` label components: each range fills the
        ``'interval'`` template (``%(lo)`` / ``%(hi)``, with the decimal
        precision part of the template) and the pieces are joined with the
        ``'separator'`` entry. Unbounded edges render as ``N.A.``.

        Parameters
        ----------
        intervals : list of (float, float)
            The allowed ranges of one level: a single entry of the
            mapping :meth:`get_intervals` returns.
        domain : str, optional
            The dataset being annotated; scopes the label lookups (a
            dataset named ``'obs'`` reads
            ``'obs.level_interval.interval'`` and
            ``'obs.level_interval.separator'``).
        """
        target = ('level_interval' if domain is None
                  else f'{domain}.level_interval')
        parts = [
            self.get_target_label('interval', target,
                                  values={'lo': lo, 'hi': hi})
            for lo, hi in intervals
        ]
        separator = self.get_target_label('separator', target)
        return (separator.join(parts)
                .replace('-inf', 'N.A.').replace('inf', 'N.A.'))

    def draw(
        self,
        xattrib: str,
        yattrib: str = 'qmu',
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = r"$-2\Delta ln(L)$",
        title: Optional[str] = None,
        datasets: Optional[list[str]] = None,
        ymin: float = 0,
        ymax: float = 7,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        draw_level_lines: bool = True,
        draw_level_intervals: bool = False,
        sigma_levels: Optional[tuple[float, ...]] = (1, 2),
        confidence_levels: Optional[tuple[float, ...]] = None
    ) -> Any:
        r"""
        Draw the likelihood scan curves with their level lines and,
        optionally, the allowed-interval annotations.

        Parameters
        ----------
        xattrib : str
            Column name of the scanned parameter values.
        yattrib : str, default 'qmu'
            Column name of the test-statistic values.
        xlabel : str, optional
            X-axis label, also filled into the interval annotations.
        ylabel : str, optional, default ``'$-2\Delta ln(L)$'``
            Y-axis label.
        title : str, optional
            Plot title.
        datasets : list of str, optional
            The datasets to draw, by name; None draws every dataset.
        ymin, ymax : float, default 0 and 7
            Y-axis limits.
        xmin, xmax : float, optional
            X-axis limits.
        draw_level_lines : bool, default True
            Draw a horizontal line at each level's threshold.
        draw_level_intervals : bool, default False
            Annotate the allowed intervals of each drawn dataset.
        sigma_levels : tuple of float, optional, default (1, 2)
            Sigma levels to indicate.
        confidence_levels : tuple of float, optional
            Confidence levels to indicate.

        Returns
        -------
        matplotlib.axes.Axes
            The plotted axes.
        """

        ax = super().draw(
            xattrib=xattrib,
            yattrib=yattrib,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            datasets=datasets,
            ymin=ymin,
            ymax=ymax,
            xmin=xmin,
            xmax=xmax
        )

        level_specs = self.get_level_specs(sigma_levels, confidence_levels)

        if draw_level_lines:
            self.draw_level_lines(ax, level_specs)

        if draw_level_intervals:
            for name in self.resolve_datasets(datasets):
                data = self.get_dataset(name, copy=False)
                self.draw_level_intervals(
                    ax,
                    data[xattrib].values,
                    data[yattrib].values,
                    xlabel=xlabel,
                    level_specs=level_specs,
                    domain=name
                )

        return ax
