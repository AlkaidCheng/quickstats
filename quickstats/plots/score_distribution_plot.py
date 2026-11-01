from collections.abc import Sequence
from typing import Any, Optional, Union

from matplotlib.axes import Axes

from .variable_distribution_plot import VariableDistributionPlot


class ScoreDistributionPlot(VariableDistributionPlot):
    """
    Plot the distribution of a classifier score for one or more sample
    groups.

    The score case of :class:`VariableDistributionPlot`: each group
    draws the distribution of the score column, normalized to unit area
    by default and without error decoration — in the typical use case,
    the signal and background response of a classifier over the unit
    interval — with optional decision boundaries marked as vertical
    lines. Everything else follows the parent: sample groups through
    `plot_options`, per-group histogram or point formats, stacking,
    selections and comparison panels.

    Examples
    --------
    Signal and background scores, with a decision boundary::

        import numpy as np
        import pandas as pd
        from quickstats.plots import ScoreDistributionPlot

        rng = np.random.default_rng(1)
        data = {
            'signal': pd.DataFrame({'score': rng.beta(4, 2, 1000)}),
            'background': pd.DataFrame({'score': rng.beta(2, 4, 1000)}),
        }
        plot = ScoreDistributionPlot(data)
        ax = plot.draw('score', boundaries=[0.6])

    Grouped samples with custom colors, the background drawn as
    points::

        data['background2'] = pd.DataFrame({'score': rng.beta(2, 5, 500)})
        plot = ScoreDistributionPlot(
            data,
            plot_options={
                'sig': {'samples': ['signal']},
                'bkg': {'samples': ['background', 'background2'],
                        'plot_format': 'errorbar'},
            },
            color_map={'sig': 'crimson', 'bkg': 'navy'},
            label_map={'sig': 'Signal', 'bkg': 'Background'},
        )
        ax = plot.draw('score', show_error=True)

    Parameters
    ----------
    data : dict of (str, pandas.DataFrame)
        The per-sample data frames, keyed by sample name.
    plot_options : dict of (str, dict), optional
        Per-group plotting options, exactly as in
        :class:`VariableDistributionPlot`: each key names a group whose
        ``samples`` entry pools the listed samples (defaulting to the
        group name itself), with optional ``plot_format``,
        ``error_format``, ``styles`` and the other entries the parent
        documents. Without this option, each sample forms its own
        group.
    color_map : dict, optional
        Color overrides by group name.
    color_cycle : ColormapType, optional
        Color cycle for groups without a `color_map` entry.
    label_map : dict, optional
        Legend-label overrides by group name.
    styles : dict or str, optional
        Style overrides, keyed by artist (``hist``, ``errorbar``,
        ``boundary`` for the decision boundaries) or scoped to one
        group (``'<group>.hist'``).
    styles_map : dict, optional
        Style overrides for individual groups, keyed by group name and
        merged over `styles`.
    config : dict, optional
        Configuration overrides, as in the parent.
    config_map : dict, optional
        Configuration overrides for individual groups.
    template : str or dict, optional
        A template configuration applied under the other options.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    STYLES = {
        'hist': {
            'zorder': -5
        },
        'boundary': {
            'ymin': 0,
            'ymax': 0.4,
            'linestyle': '--',
            'color': 'k'
        },
        'xtick': {
            'locator': 'maxn',
            'steps': [10]
        },
        'ytick': {
            'locator': 'maxn',
            'steps': [10],
            'prune': 'lower'
        }
    }

    CONFIG = {
        # legend swatch for a histogram polygon, 'line' or 'box': 'line'
        # renders an outline-only (step) histogram's swatch as a line
        # matching the drawn outline; a filled histogram keeps its box
        # with either option
        'polygon_legend_handle': 'line',
    }

    def draw(
        self,
        score_attrib: str,
        weight_attrib: Optional[str] = None,
        datasets: Optional[list[str]] = None,
        selection: Optional[str] = None,
        xlabel: Optional[str] = 'Score',
        ylabel: Optional[str] = None,
        title: Optional[str] = None,
        unit: Optional[str] = None,
        bins: Union[int, Sequence[float]] = 25,
        bin_range: Optional[Sequence[float]] = (0, 1),
        boundaries: Optional[list[float]] = None,
        clip_weight: bool = True,
        underflow: bool = False,
        overflow: bool = False,
        divide_bin_width: bool = False,
        normalize: bool = True,
        show_error: bool = False,
        stacked: bool = False,
        xmin: Optional[float] = 0,
        xmax: Optional[float] = 1,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        ypad: float = 0.3,
        variable_scale: Optional[float] = None,
        logx: bool = False,
        logy: bool = False,
        comparison_options: Optional[dict[str, Any]] = None,
        legend_order: Optional[list[str]] = None,
    ) -> Union[Axes, tuple[Axes, Axes]]:
        """
        Draw the score distribution of each sample group.

        The parameters follow :meth:`VariableDistributionPlot.draw`,
        with the score-specific names and defaults below.

        Parameters
        ----------
        score_attrib : str
            Name of the score column in the dataframes.
        weight_attrib : str, optional
            Name of the weight column; unweighted when not given.
        boundaries : list of float, optional
            Decision boundaries marked as vertical lines, styled by the
            ``boundary`` styles entry.
        xlabel : str, optional, default 'Score'
            X-axis label.
        ylabel : str, optional
            Y-axis label; ``None`` resolves the ``default_ylabel``
            config entry for the normalization state.
        title : str, optional
            Title of the plot, drawn with the ``title`` styles entry.
        bins : int or sequence of float, default 25
            Number of bins, or the bin edges.
        bin_range : sequence of float, default (0, 1)
            The histogram range; ``None`` follows the data. The x-axis
            limits `xmin` / `xmax` default to the same unit interval —
            adjust them together with a non-default range.
        normalize : bool, default True
            Normalize each group's distribution to unit area.
        show_error : bool, default False
            Draw the error decoration; off by default, since a score
            distribution is usually shown without errors.

        Returns
        -------
        matplotlib.axes.Axes, or a tuple of two
            The plot axes, plus the comparison axes when
            `comparison_options` is given.
        """
        axes = super().draw(
            column_name=score_attrib,
            weight_name=weight_attrib,
            datasets=datasets,
            selection=selection,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            unit=unit,
            bins=bins,
            bin_range=bin_range,
            clip_weight=clip_weight,
            underflow=underflow,
            overflow=overflow,
            divide_bin_width=divide_bin_width,
            normalize=normalize,
            show_error=show_error,
            stacked=stacked,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            ypad=ypad,
            variable_scale=variable_scale,
            logx=logx,
            logy=logy,
            comparison_options=comparison_options,
            legend_order=legend_order,
        )
        if boundaries is not None:
            main_ax = axes[0] if isinstance(axes, tuple) else axes
            boundary_styles = self.get_target_styles('boundary')
            for boundary in boundaries:
                main_ax.axvline(x=boundary, **boundary_styles)
        return axes
