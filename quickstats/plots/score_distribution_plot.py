from copy import deepcopy
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from quickstats.maths.histograms import bin_edge_to_bin_center, histogram
from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat, PlotFormat, as_dataframe
from quickstats.plots.colors import ColorType, ColormapType

class ScoreDistributionPlot(AbstractPlot):
    """
    Plot the score distribution of one or more sample groups.

    Each key of `plot_options` is a named sample group drawn as a histogram
    (``plot_format='hist'``) or as points with errors
    (``plot_format='errorbar'``), normalized to unit area by default; a
    group pools the rows of its listed samples. Without `plot_options`,
    each sample forms its own group. Optional score boundaries are marked
    with vertical lines.

    The named targets are the group keys. Colors resolve through `color_map`,
    labels through `label_map`, and styles through `styles` / `styles_map`
    with the artist-qualified keys ``hist``, ``errorbar`` and ``boundary``
    (and the domain-qualified ``'<group>.<artist>'`` form); a group's own
    ``plot_options[group]['styles']`` layers on top of the resolved styles.

    Parameters
    ----------
    data : dict of (str, pandas.DataFrame)
        The per-sample data frames, keyed by sample name.
    plot_options : dict of (str, dict), optional
        Per-group plotting options, of the form
        ``{ <group>: {'samples': [<sample names>], 'plot_format': 'hist'
        or 'errorbar', 'styles': <artist options>} }``. Each entry is
        optional: ``samples`` defaults to the group name itself,
        ``plot_format`` to ``config['plot_format']`` and ``styles`` to the
        resolved framework styles. Without this option, each sample forms
        its own group.
    color_map : dict, optional
        Color overrides by group name.
    color_cycle : ColormapType, optional
        Color cycle for groups without a `color_map` entry.
    label_map : dict, optional
        Legend label overrides by group name.
    styles : dict or str, optional
        Style overrides, keyed by artist (``hist``, ``errorbar``,
        ``boundary``) with the domain-qualified ``'<group>.<artist>'`` form.
    styles_map : dict, optional
        Per-domain style overrides, merged over `styles`.
    config : dict, optional
        Configuration overrides (see ``CONFIG``).
    template : str or dict, optional
        A template configuration applied under the other options.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    parse_dataset = staticmethod(as_dataframe)
    DATA_FORMAT = DataFormat.MAPPING

    STYLES = {
        "hist": {
            "zorder": -5
        },
        "boundary": {
            "ymin": 0,
            "ymax": 0.4,
            "linestyle": "--",
            "color": "k"
        },
        "xtick": {
            "locator": "maxn",
            "steps": [10]
        },
        "ytick": {
            "locator": "maxn",
            "steps": [10],
            "prune": "lower"
        }
    }

    CONFIG = {
        # legend swatch for a histogram polygon, 'line' or 'box': 'line'
        # renders an outline-only (step) histogram's swatch as a line matching
        # the drawn outline, 'box' keeps the box; a filled histogram keeps its
        # box with either option
        "polygon_legend_handle": "line",
        # how a group whose plot_options entry gives no 'plot_format' is
        # drawn: 'hist' (a histogram) or 'errorbar' (points with error bars)
        "plot_format": "hist",
        # the y-axis label a draw resolves when `ylabel` is not given, keyed
        # by the normalization state; {bin_width} is filled from the binning
        'default_ylabel': {
            'unnormalized': 'Events / {bin_width:.2f}',
            'normalized': 'Fraction of Events / {bin_width:.2f}',
        },
    }

    def __init__(self, data: dict[str, pd.DataFrame],
                 plot_options: Optional[dict[str, dict]] = None,
                 color_map: Optional[dict[str, ColorType]] = None,
                 color_cycle: Optional[ColormapType] = None,
                 label_map: Optional[dict[str, str]] = None,
                 styles: Optional[Union[dict, str]] = None,
                 styles_map: Optional[dict[str, Any]] = None,
                 config: Optional[dict[str, Any]] = None,
                 template: Optional[Union[dict, str]] = None,
                 figure_index: Optional[int] = None,
                 verbosity: Union[int, str] = 'INFO') -> None:
        self.plot_options = plot_options
        super().__init__(data=data,
                         color_map=color_map,
                         color_cycle=color_cycle,
                         label_map=label_map,
                         styles=styles,
                         styles_map=styles_map,
                         config=config,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)

    def draw(self, column_name: str = "score", weight_name: Optional[str] = "weight",
             xlabel: Optional[str] = "Score",
             ylabel: Optional[str] = None,
             normalize: bool = True,
             boundaries: Optional[list[float]] = None, nbins: int = 25,
             xmin: float = 0, xmax: float = 1,
             ymin: float = 0, ymax: float = 1, logy: bool = False) -> Axes:
        """Draw the score distribution of each sample group.

        Parameters
        ----------
        column_name : str, default "score"
            Name of the score variable in the dataframe.
        weight_name : Optional[str], default "weight"
            If specified, weight the histogram by this variable.
        xlabel : str, optional, default "Score"
            Label of x-axis; ``None`` draws none.
        ylabel : str, optional
            Label of y-axis; ``None`` resolves the
            ``config['default_ylabel']`` entry for the normalization
            state. A ``{bin_width}`` field is filled from the binning.
        normalize : bool, default True
            Normalize each group's distribution to unit area.
        boundaries : Optional[list of float], default None
            If specified, draw score boundaries at the given values.
        nbins : int, default 25
            Number of histogram bins.
        xmin, xmax : float, default 0, 1
            X-axis range.
        ymin, ymax : float, default 0, 1
            Y-axis range.
        logy : bool, default False
            Use a logarithmic y-axis.
        """
        self.reset_metadata()
        ax = self.draw_frame(logy=logy)
        plot_options = self.resolve_plot_options()
        for group, options in plot_options.items():
            df = pd.concat(
                [self.get_dataset(sample, copy=False) for sample in options['samples']],
                ignore_index=True
            )
            weights = df[weight_name].to_numpy() if weight_name is not None else None
            plot_format = options['plot_format']

            if plot_format == PlotFormat.HIST:
                self._draw_hist(ax, df[column_name].to_numpy(), weights,
                                group, options['styles'], nbins, xmin, xmax,
                                normalize=normalize)
            elif plot_format == PlotFormat.ERRORBAR:
                self._draw_errorbar(ax, df[column_name].to_numpy(), weights,
                                    group, options['styles'], nbins, xmin, xmax,
                                    normalize=normalize)
            else:
                # PlotFormat.parse maps None to None
                raise ValueError(f'invalid plot format: {plot_format}')

        bin_width = (xmax - xmin) / nbins
        if ylabel is None:
            ylabel = self.config['default_ylabel'][
                'normalized' if normalize else 'unnormalized']
        ylabel = ylabel.format(bin_width=bin_width)

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)

        # render any framework-registered artists (add_hline, ...)
        self.finalize()
        if self.config['draw_legend']:
            self.draw_legend(ax)

        if boundaries is not None:
            boundary_styles = self.get_target_styles('boundary')
            for boundary in boundaries:
                ax.axvline(x=boundary, **boundary_styles)
        return ax

    def resolve_plot_options(self) -> dict[str, dict[str, Any]]:
        """Validate and standardize the group plot options.

        Without `plot_options`, each sample forms its own group. Each
        resolved entry carries its validated samples, its parsed plot
        format, and the framework-resolved artist styles with the group's
        own styles layered on top.

        Returns
        -------
        dict of (str, dict)
            ``{<group>: {'samples': [...], 'plot_format': PlotFormat,
            'styles': {...}}}``

        Raises
        ------
        ValueError
            If a group lists no samples, a duplicated sample, or a sample
            absent from the data.
        """
        plot_options = self.plot_options
        if plot_options is None:
            plot_options = {name: {} for name in self.dataset_names}
        resolved = {}
        for group, options in plot_options.items():
            options = deepcopy(options)
            samples = options.setdefault('samples', [group])
            if not samples:
                raise ValueError(f'no samples specified for the group "{group}"')
            if len(set(samples)) != len(samples):
                raise ValueError(
                    f'found duplicated samples for the group "{group}": {samples}'
                )
            known = set(self.dataset_names)
            missing = [sample for sample in samples if sample not in known]
            if missing:
                raise ValueError(
                    f'the group "{group}" lists samples absent from the data: '
                    f'{missing}'
                )
            plot_format = PlotFormat.parse(
                options.get('plot_format', self.config['plot_format'])
            )
            base_styles = self.get_target_styles(plot_format.artist, group,
                                                 default_label=group)
            styles = self._merge_group_styles(base_styles,
                                              options.get('styles', {}))
            if 'color' not in styles:
                # the cycle advances only for a group that takes a color from
                # it, so a mapped or explicitly styled group does not consume
                # the color the next unmapped one draws
                styles['color'] = self.get_next_color()
            options.update({'plot_format': plot_format, 'styles': styles})
            resolved[group] = options
        return resolved

    def _draw_hist(self, ax: Axes, values: np.ndarray,
                   weights: Optional[np.ndarray], group: str,
                   styles: dict[str, Any], nbins: int,
                   xmin: float, xmax: float,
                   normalize: bool = True) -> None:
        if normalize:
            # unit weights for unweighted input, so the bin heights sum to
            # one in both cases
            if weights is None:
                weights = np.ones(values.shape, dtype=float)
            weights = weights / weights.sum()
        _, _, patches = ax.hist(values, nbins, range=(xmin, xmax),
                                weights=weights, **styles)
        # a step histogram returns its polygons in a list, a bar histogram one
        # BarContainer; the label is passed explicitly because a bar histogram
        # labels its first bar while the container itself carries a hidden
        # '_container' label
        handle = patches[0] if isinstance(patches, list) else patches
        self.update_legend_handles({'hist': handle}, domain=group,
                                   labels={'hist': styles.get('label')})

    def _draw_errorbar(self, ax: Axes, values: np.ndarray,
                       weights: Optional[np.ndarray], group: str,
                       styles: dict[str, Any], nbins: int,
                       xmin: float, xmax: float,
                       normalize: bool = True) -> None:
        # 'auto' errors give the Poisson interval for unit weights and the
        # sumw2 error otherwise
        y, bin_edges, yerr = histogram(
            values, weights=weights, bins=nbins, bin_range=(xmin, xmax),
            normalize=normalize, evaluate_error=True, error_mode='auto')
        bin_centers = bin_edge_to_bin_center(bin_edges)
        handle = ax.errorbar(bin_centers, y, yerr=yerr, **styles)
        self.update_legend_handles({'errorbar': handle}, domain=group)

    @staticmethod
    def _merge_group_styles(styles: dict[str, Any],
                            group_styles: dict[str, Any]) -> dict[str, Any]:
        """Layer a group's own plot_options styles over the resolved styles,
        dropping any data-control keys that would collide with the draw
        call's own arguments."""
        merged = dict(styles)
        merged.update(group_styles)
        for reserved in ('bins', 'range', 'weights', 'x', 'y', 'yerr'):
            merged.pop(reserved, None)
        return merged
