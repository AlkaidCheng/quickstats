from __future__ import annotations

from typing import Optional, Union, Any
from collections.abc import Callable, Sequence
from collections import defaultdict

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Normalize, LogNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

from quickstats.core import mappings as mp
from quickstats.maths.interpolation import interpolate_2d
from quickstats.maths.numerics import pivot_table
from .multi_data_plot import MultiDataPlot
from .template import (
    format_axis_ticks,
    convert_size,
    contour_to_shapes
)
from .colors import ColorType, ColormapType

class General2DPlot(MultiDataPlot):
    r"""
    Plot a 2D scalar field as a colormesh, as contours, or as a scatter.

    Each dataset of `data` is a named target, read from three of its
    columns: the x and y coordinates of the sampled points and the z value
    they carry (`xattrib`, `yattrib` and `zattrib` of :meth:`draw`). The
    points need not lie on a grid — they are interpolated onto one before
    drawing, with the method and resolution of the ``interpolation`` and
    ``num_grid_points`` config options; ``interpolation=None`` pivots the
    raw points into a grid instead, for data already sampled on one.

    :meth:`draw` selects what is drawn on that grid: a colormesh
    (``draw_colormesh``, on by default), contour lines with their inline
    labels (``draw_contour``, ``draw_clabel``), filled contour bands
    (``draw_contourf``) and a scatter of the input points
    (``draw_scatter``). All targets share one z range, so their colors are
    comparable across datasets; each gets its own colorbar, and successive
    colorbars stack to the right of the axes. Pass `colorbar_targets` to
    draw only some of them, or `zmin` / `zmax` (or a `norm`) to set the
    range by hand.

    A colormesh and a contour take a colormap rather than a color. Each
    artist carries its own (``plasma`` for the colormesh, ``GnBu`` for the
    contours), and a `color_cycle_map` entry replaces it: keyed by artist
    (``'contour'``) for every target, by target (``'A'``, or ``'A.*'``) for
    all of one target's fields, or by both (``'A.contour'``) for one field
    of one target, the more specific entry winning. The `cmap` draw
    argument overrides them all for a single draw, and a ``cmap`` styles
    entry sets an artist's own. Giving
    contours a ``colors`` entry draws them in flat colors and replaces the
    colormap. The scatter overlay does take a color: `color_map` sets it,
    keyed by target name, and a target without an entry takes the color of
    the ``scatter`` styles. `label_map` gives the legend labels, keyed by
    target name as well.

    Contour labels are drawn inline on the lines when ``draw_clabel`` is on,
    formatted by the ``fmt`` of the ``clabel`` styles entry (``'%1.3f'``, any
    format matplotlib's ``clabel`` accepts). They are placed where matplotlib
    finds room unless `clabel_loc` names the data coordinates to put them at,
    one ``(x, y)`` per label, each label landing on the contour nearest the
    point given.

    Styles are keyed by artist — ``pcolormesh``, ``contour``, ``contourf``,
    ``clabel``, ``scatter``, ``colorbar``, ``colorbar_label``,
    ``colorbar_axis``, ``axis_divider`` and ``legend`` — and by target with
    the qualified key ``<target>.<artist>``, so
    ``styles={'A.contour': {'linewidths': 1}}`` thins the contours of
    target ``A`` alone.

    Parameters
    ----------
    data : pandas.DataFrame or dict of (str, pandas.DataFrame)
        Input data. Either a single DataFrame or a dictionary mapping
        target names to DataFrames.
    color_map : dict, optional
        Color overrides by target name, applied to the scatter overlay.
        The colormesh and the contours take a colormap instead, set
        through `cmap` or a ``cmap`` styles entry.
    color_cycle : ColormapType, optional
        The plot's colormap, from which the axes take their color cycle and
        anything without a mapped colormap of its own falls back.
    color_cycle_map : dict, optional
        Colormaps by artist, by target, or by both, replacing the colormap
        of the fields they address (see above).
    label_map : dict, optional
        Legend label overrides by target name.
    styles : dict or str, optional
        Style overrides, including the artist- and target-qualified keys
        listed above.
    styles_map : dict, optional
        Per-domain style overrides, merged over `styles`.
    config : dict, optional
        Configuration overrides:

        - ``interpolation``: the method the sampled points are interpolated
          onto the drawing grid with (any method of
          :func:`~quickstats.maths.interpolation.interpolate_2d`, ``'cubic'``
          by default); None pivots the raw points into a grid instead, for
          data already sampled on one.
        - ``num_grid_points``: the number of grid points per axis the
          interpolation produces (500 by default).
        - ``contour_shape``: collect each target's drawn contours as shapes
          into ``contour_shapes``, keyed by target (off by default; needs the
          optional alphashape package).
        - ``alphashape_alpha``: how tightly those shapes follow their contour,
          larger values hugging it more closely (2 by default).

        The inherited options apply as well, ``draw_legend`` among them.
    config_map : dict, optional
        Per-target configuration overrides.
    analysis_label_options : dict or str, optional
        Options for the analysis label block; not drawn when omitted.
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

    Examples
    --------
    A scalar field sampled on nine points, drawn as a colormesh with
    contours on top::

        import pandas as pd
        from quickstats.plots import General2DPlot

        data = pd.DataFrame({
            'x': [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            'y': [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
            'z': [4.0, 2.0, 3.0, 2.0, 0.0, 1.5, 3.5, 1.5, 2.5],
        })
        plot = General2DPlot(data)
        ax = plot.draw('x', 'y', 'z', draw_contour=True,
                       xlabel='x', ylabel='y', zlabel='z')
    """

    COLOR_CYCLE: str = 'default'

    STYLES: dict[str, Any] = {
        'pcolormesh': {
            'cmap': 'plasma',
            'shading': 'auto',
            'rasterized': True
        },
        'colorbar': {
            'pad': 0.02,
        },
        'contour': {
            'cmap': 'GnBu',
            'linestyles': 'solid',
            'linewidths': 2
        },
        'contourf': {
            'cmap': 'GnBu',
            'alpha': 0.5,
            'zorder': 0
        },
        'scatter': {
            'c': 'hh:darkpink',
            'marker': 'o',
            's': 40,
            'edgecolors': 'hh:darkblue',
            'alpha': 0.7,
            'linewidth': 1,
        },
        'legend': {
            'handletextpad': 0.5
        },
        'clabel': {
            'inline': True,
            'fontsize': 10,
            'fmt': '%1.3f'
        },
        'axis_divider': {
            'position': 'right',
            'size': 0.3,
            'pad': 0.1
        }
    }

    CONFIG: dict[str, Any] = {
        'interpolation': 'cubic',
        'num_grid_points': 500,
        'contour_shape': False,
        'alphashape_alpha': 2
    }

    def __init__(
        self,
        data: Union[pd.DataFrame, dict[str, pd.DataFrame]],
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = None,
        color_cycle_map: Optional[dict[str, ColormapType]] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, Union[dict[str, Any], str]]] = None,
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        analysis_label_options: Optional[Union[str, dict[str, Any]]] = None,
        template: Optional[Union[dict[str, Any], str]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = 'INFO',
    ) -> None:
        """
        Initialize General2DPlot.

        Parameters
        ----------
        data : pandas.DataFrame or dict of (str, pandas.DataFrame)
            Input data. Either a single DataFrame or a dictionary mapping
            target names to DataFrames.
        color_map : dict, optional
            Color overrides by target name, applied to the scatter overlay.
        color_cycle : ColormapType, optional
            The plot's colormap, which the axes cycle through and which
            anything without a mapped colormap falls back to.
        color_cycle_map : dict, optional
            Colormaps by artist, by target, or by both.
        label_map : dict, optional
            Legend label overrides by target name.
        styles : dict or str, optional
            Style overrides, keyed by artist and, for one target, by
            ``<target>.<artist>``.
        styles_map : dict, optional
            Per-domain style overrides, merged over `styles`.
        config : dict, optional
            Configuration overrides: ``interpolation``, ``num_grid_points``,
            ``contour_shape`` and ``alphashape_alpha`` (see the class
            docstring).
        config_map : dict, optional
            Per-target configuration overrides.
        analysis_label_options : dict or str, optional
            Options for the analysis label block; not drawn when omitted.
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
        self.Z_interp: dict[Optional[str], np.ndarray] = {}
        self.axis_divider: Optional[Any] = None
        self.caxs: list[Axes] = []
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
            analysis_label_options=analysis_label_options,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity,
        )

    def reset_metadata(self) -> None:
        """Reset plot metadata."""
        super().reset_metadata()
        self.Z_interp = {}
        self.contour_shapes = {}
        self.axis_divider = None
        self.caxs = []

    def resolve_target_styles(
        self,
        targets: list[Optional[str]],
        norm: Optional[Normalize] = None,
        cmap: Optional[str] = None,
        clabel_loc: Optional[Sequence[tuple[float, float]]] = None,
        contour_levels: Optional[list[float]] = None
    ) -> dict[Optional[str], dict[str, Any]]:
        """
        Resolve the styles of every artist, for each target.

        Parameters
        ----------
        targets : List[Optional[str]]
            The targets to resolve styles for
        norm : Optional[Normalize], default None
            Normalization shared by the colormesh and the contours
        cmap : Optional[str], default None
            Colormap for the colormesh and the contours, overriding their
            styles entries when given
        clabel_loc : Optional[Sequence[Tuple[float, float]]], default None
            Data positions to place the contour labels at, one per label;
            without them each label sits where matplotlib finds room
        contour_levels : Optional[List[float]], default None
            Contour levels, overriding the styles entry when given

        Returns
        -------
        Dict[Optional[str], Dict[str, Any]]
            The resolved styles of each artist, keyed by target then by
            artist
        """
        target_styles = {}
        for target in targets:
            styles: dict[str, Any] = defaultdict(dict)
            # the scatter overlay is the one artist carrying the target's
            # identity: color_map fills its color and label_map its label. The
            # colormap fields take neither, which their resolution knows.
            styles['scatter'] = self.get_target_styles('scatter', target=target)

            pcm = self.get_target_styles('pcolormesh', target=target)
            pcm.setdefault('norm', norm)
            if cmap is not None:
                pcm['cmap'] = cmap
            styles['pcolormesh'] = pcm

            for artist in ('contour', 'contourf'):
                # the class styles supply the default cmap; matplotlib rejects
                # a contour call carrying both colors and cmap, so a 'colors'
                # entry takes precedence and drops the colormap
                field = self.get_target_styles(artist, target=target)
                field.setdefault('norm', norm)
                if contour_levels is not None:
                    field['levels'] = contour_levels
                else:
                    field.setdefault('levels', None)
                if 'colors' in field:
                    field.pop('cmap', None)
                elif cmap is not None:
                    field['cmap'] = cmap
                styles[artist] = field

            # the contour labels, the colorbar and the axis it sits on
            # decorate the field rather than naming a target of their own, so
            # none of them takes the mapped color, and ax.clabel takes no
            # label keyword either
            for artist in ('clabel', 'colorbar', 'colorbar_label',
                           'colorbar_axis', 'axis_divider'):
                entry = self.get_target_styles(artist, target=target)
                entry.pop('color', None)
                entry.pop('label', None)
                styles[artist] = entry

            clabel = styles['clabel']
            if clabel_loc is not None:
                clabel['manual'] = clabel_loc
            else:
                clabel.setdefault('manual', None)

            target_styles[target] = styles
        return target_styles

    def get_global_norm(
        self,
        zattrib: str,
        targets: list[str],
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None
    ) -> Normalize:
        """
        The normalization spanning `zattrib` over every target, so that the
        colors of several targets are comparable.

        Parameters
        ----------
        zattrib : str
            Column name for the z values
        targets : List[str]
            The targets to span
        transform : Optional[Callable[[numpy.ndarray], numpy.ndarray]], default None
            Applied to the z values before the range is taken

        Returns
        -------
        Normalize
            The shared normalization

        Raises
        ------
        ValueError
            If no target is given, a target is not loaded, or a target's
            data has no `zattrib` column
        """
        if not targets:
            raise ValueError('No targets specified')

        unknown = [target for target in targets if target not in self.data]
        if unknown:
            raise ValueError(
                f'Invalid targets specified: {sorted(map(str, unknown))}'
            )
        without_column = [target for target in targets
                          if zattrib not in self.data[target]]
        if without_column:
            raise ValueError(
                f'No column "{zattrib}" in the data of '
                f'{sorted(map(str, without_column))}'
            )

        vmin, vmax = np.inf, -np.inf
        for target in targets:
            z = self.data[target][zattrib].values
            if transform is not None:
                z = transform(z)
            vmin = min(vmin, np.min(z))
            vmax = max(vmax, np.max(z))

        return Normalize(vmin=vmin, vmax=vmax)

    def get_interp_data(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        domain: Optional[str] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Interpolate the sampled points onto the drawing grid.

        Parameters
        ----------
        x, y, z : numpy.ndarray
            The sampled coordinates and the value at each point
        domain : str, optional
            The target the grid belongs to; unused here, it keys any
            per-target bookkeeping a subclass derives from the grid

        Returns
        -------
        Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
            X grid, Y grid, interpolated Z values
        """
        interp_method = self.config.get('interpolation')
        if interp_method:
            n = self.config['num_grid_points']
            # collinear points (a constant x or y column) give the underlying
            # triangulation no area to work with; raise an actionable error
            # instead of a raw scipy QhullError
            if np.ptp(x) == 0 or np.ptp(y) == 0:
                raise ValueError(
                    'cannot interpolate collinear data: the x or y values are '
                    'constant; pass interpolation=None to grid the raw points'
                )
            return interpolate_2d(x, y, z, method=interp_method, n=n)
        return pivot_table(x, y, z, missing=np.nan)

    def select_colorbar_target(self, handles: dict[str, Any]) -> Optional[Any]:
        """Select appropriate target for colorbar from available handles."""
        for key in ['pcm', 'contourf', 'contour']:
            if key in handles:
                return handles[key]
        return None

    def draw_colorbar(
        self,
        ax: Axes,
        mappable: Any,
        styles: dict[str, Any]
    ) -> Any:
        """Append a colorbar for `mappable` beside `ax` and return it.

        Successive colorbars stack to the right of the axis, their padding
        widening for the tick labels of the ones already drawn.
        """
        if self.axis_divider is None:
            self.axis_divider = make_axes_locatable(ax)

        pad = styles['axis_divider'].get('pad', 0.05)
        if isinstance(pad, str):
            pad = convert_size(pad)

        orig_pad = pad
        for cax_i in self.caxs[-1:]:
            # Adjust padding based on existing colorbars
            axis_width = cax_i.get_tightbbox().width
            cbar_width = cax_i.get_window_extent().width
            ticks_width = axis_width - cbar_width
            pad_width = self.caxs[0].get_tightbbox().xmin - ax.get_tightbbox().xmax
            width_ratio = ticks_width / pad_width
            pad += orig_pad * width_ratio

        axis_divider_styles = mp.concat((styles['axis_divider'], {'pad': pad}))
        cax = self.axis_divider.append_axes(**axis_divider_styles)

        cbar = ax.figure.colorbar(mappable, cax=cax, **styles['colorbar'])
        if styles['colorbar_label'].get('label'):
            cbar.set_label(**styles['colorbar_label'])

        format_axis_ticks(cax, **styles['colorbar_axis'])
        self.caxs.append(cax)

        return cbar

    def draw_single_data(
        self,
        ax: Axes,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        zlabel: Optional[str] = None,
        draw_colormesh: bool = True,
        draw_contour: bool = False,
        draw_contourf: bool = False,
        draw_clabel: bool = True,
        draw_scatter: bool = False,
        draw_colorbar: bool = True,
        styles: Optional[dict[str, Any]] = None,
        domain: Optional[str] = None,
    ) -> None:
        """Draw single dataset with selected plot types."""
        # `styles` arrives fully resolved from resolve_target_styles; merging
        # self.styles underneath again would resurrect keys the resolution
        # deliberately dropped (e.g. a cmap popped in favor of 'colors')
        styles = defaultdict(dict, mp.concat((styles,), copy=True))

        # Get interpolated data if needed
        if draw_colormesh or draw_contour or draw_contourf:
            X, Y, Z = self.get_interp_data(x, y, z, domain=domain)
            self.Z_interp[domain] = Z

        handles: dict[str, Any] = {}

        # Draw selected plot types
        if draw_colormesh:
            handles['pcm'] = ax.pcolormesh(X, Y, Z, **styles['pcolormesh'])

        contour_handle = None
        if draw_contour:
            contour = ax.contour(X, Y, Z, **styles['contour'])
            handles['contour'] = contour
            if draw_clabel:
                handles['clabel'] = ax.clabel(contour, **styles['clabel'])
            contour_handle = contour

        if draw_contourf:
            contourf = ax.contourf(X, Y, Z, **styles['contourf'])
            handles['contourf'] = contourf
            contour_handle = contourf

        if self.config['contour_shape'] and (contour_handle is not None):
            alpha = self.config['alphashape_alpha']
            self.contour_shapes[domain] = contour_to_shapes(contour_handle, alpha)

        if draw_scatter:
            handles['scatter'] = ax.scatter(x, y, **styles['scatter'])

        if draw_colorbar:
            mappable = self.select_colorbar_target(handles)
            if mappable:
                styles['colorbar_label'].setdefault('label', zlabel)
                handles['cbar'] = self.draw_colorbar(ax, mappable, styles)

        # only the drawable field/scatter artists carry legend meaning; the
        # contour labels (Text) and the colorbar are not legend handles
        legend_handles = {key: handle for key, handle in handles.items()
                          if key in ('pcm', 'contour', 'contourf', 'scatter')}
        self.update_legend_handles(legend_handles, domain=domain)

    def draw(
        self,
        xattrib: str,
        yattrib: str,
        zattrib: str,
        targets: Optional[list[str]] = None,
        colorbar_targets: Optional[list[str]] = None,
        legend_order: Optional[list[str]] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        zlabel: Optional[str] = None,
        title: Optional[str] = None,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        zmin: Optional[float] = None,
        zmax: Optional[float] = None,
        logx: bool = False,
        logy: bool = False,
        logz: bool = False,
        norm: Optional[Normalize] = None,
        cmap: Optional[str] = None,
        draw_colormesh: bool = True,
        draw_contour: bool = False,
        draw_contourf: bool = False,
        draw_scatter: bool = False,
        draw_clabel: bool = True,
        draw_colorbar: bool = True,
        clabel_loc: Optional[Sequence[tuple[float, float]]] = None,
        contour_levels: Optional[list[float]] = None,
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> Axes:
        """
        Draw complete 2D plot with all components.

        Parameters
        ----------
        xattrib : str
            Column name for x values
        yattrib : str
            Column name for y values
        zattrib : str
            Column name for z values
        targets : Optional[List[str]], default None
            List of targets to plot. If None, plots all available targets
        colorbar_targets : Optional[List[str]], default None
            Targets to draw colorbars for. If None, uses all targets
        legend_order : Optional[List[str]], default None
            Custom order for legend entries
        xlabel, ylabel, zlabel : Optional[str], default None
            Axis labels
        title : Optional[str], default None
            Plot title
        ymin, ymax : Optional[float], default None
            Y-axis limits
        xmin, xmax : Optional[float], default None
            X-axis limits
        zmin, zmax : Optional[float], default None
            Z-axis (colorbar) limits. Cannot be used with norm
        logx, logy : bool, default False
            Use logarithmic scale for axes
        logz : bool, default False
            Use logarithmic scale for colorbar
        norm : Optional[Normalize], default None
            Custom normalization for colorbar. Cannot be used with zmin/zmax
        cmap : Optional[str], default None
            Colormap name for plot. If None, the styles value applies
            ('plasma' for pcolormesh, 'GnBu' for contours)
        draw_colormesh : bool, default True
            Draw pcolormesh plot
        draw_contour : bool, default False
            Draw contour lines
        draw_contourf : bool, default False
            Draw filled contours
        draw_scatter : bool, default False
            Draw scatter plot
        draw_clabel : bool, default True
            Add contour labels (if draw_contour is True)
        draw_colorbar : bool, default True
            Draw colorbar
        clabel_loc : Optional[Sequence[Tuple[float, float]]], default None
            Data positions to place the contour labels at, one per label
            (the ``clabel`` styles entry holds their format and font)
        contour_levels : Optional[List[float]], default None
            Specific levels for contours
        transform : Optional[Callable[[np.ndarray], np.ndarray]], default None
            Transform to apply to z values before plotting

        Returns
        -------
        matplotlib.axes.Axes
            The plotted axes

        Raises
        ------
        RuntimeError
            If no targets to plot
        ValueError
            If incompatible options specified (e.g., both norm and zmin/zmax)

        Notes
        -----
        - clabel_loc applies only when draw_contour and draw_clabel are
          enabled
        - The transform is applied before any normalization
        """
        self.reset_metadata()

        ax = self.draw_frame(logx=logx, logy=logy)

        targets = self.resolve_targets(targets)
        if not targets:
            raise RuntimeError('No targets to draw')

        if colorbar_targets is None:
            colorbar_targets = list(targets)
        else:
            # validate against the drawn targets so a typo raises instead of
            # silently dropping every colorbar
            colorbar_targets = self._resolve_selection(
                colorbar_targets, targets, 'colorbar target')

        norm_cls = LogNorm if logz else Normalize
        if (zmin is not None) or (zmax is not None):
            if norm is not None:
                raise ValueError('Cannot specify both (zmin, zmax) and norm')
            if (zmin is None) or (zmax is None):
                raise ValueError(
                    'zmin and zmax must be given together (or use norm)'
                )
            norm = norm_cls(vmin=zmin, vmax=zmax)
        elif norm is None:
            global_norm = self.get_global_norm(zattrib, targets, transform)
            norm = norm_cls(vmin=global_norm.vmin, vmax=global_norm.vmax)

        target_styles = self.resolve_target_styles(
            targets=targets,
            norm=norm,
            cmap=cmap,
            clabel_loc=clabel_loc,
            contour_levels=contour_levels
        )

        for target in targets:
            data = self.data[target]
            x = data[xattrib].values
            y = data[yattrib].values
            z = data[zattrib].values

            if transform is not None:
                z = transform(z)

            self.draw_single_data(
                ax, x, y, z,
                zlabel=zlabel,
                draw_colormesh=draw_colormesh,
                draw_contour=draw_contour,
                draw_contourf=draw_contourf,
                draw_scatter=draw_scatter,
                draw_clabel=draw_clabel,
                draw_colorbar=draw_colorbar and target in colorbar_targets,
                styles=target_styles.get(target),
                domain=target,
            )

        # Finalize plot
        self.draw_axis_components(
            ax,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title
        )

        self.set_axis_range(
            ax,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax
        )

        self.finalize()

        if legend_order is not None:
            self.legend_order = legend_order
        else:
            self.legend_order = self.get_labelled_legend_domains()

        if self.config['draw_legend']:
            self.draw_legend(ax)

        return ax
