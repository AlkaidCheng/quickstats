from __future__ import annotations

from typing import Optional, Union, Any
from collections.abc import Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle

from quickstats.core import mappings as mp
from quickstats.core.typing import ARRAY_TYPES
from quickstats.maths.numerics import get_nan_shapes
from quickstats.utils.string_utils import remove_neg_zero
from .general_2D_plot import General2DPlot
from .likelihood_mixin import LikelihoodMixin
from .colors import ColorType, ColormapType

class Likelihood2DPlot(LikelihoodMixin, General2DPlot):
    r"""
    Plot 2D likelihood scans: contours of the test statistic over the
    two scanned parameters at the requested sigma or confidence levels,
    with a marker at the best-fit point (a star by default, restyled
    through the ``bestfit`` styles entry). The likelihood surface
    itself can be drawn underneath as a colormesh with a colorbar, and
    regions where the scan has no value can be shaded.

    Examples
    --------
    A paraboloid scan of two parameters, drawn with the default 1- and
    2-sigma contour lines and the best-fit star::

        grid = np.linspace(-2, 2, 15)
        x, y = np.meshgrid(grid, grid)
        df = pd.DataFrame({'mu': x.ravel(), 'k': y.ravel(),
                           'qmu': (x ** 2 + y ** 2).ravel()})
        Likelihood2DPlot(df).draw('mu', 'k', xlabel=r'$\mu$',
                                  ylabel=r'$\kappa$')

    Filled 68% and 95% CL regions over the likelihood surface::

        Likelihood2DPlot(df).draw(
            'mu', 'k', elements=('colormesh', 'contourf', 'bestfit'),
            sigma_levels=None, confidence_levels=(0.68, 0.95))

    Custom colors for the contour lines, and a larger best-fit star::

        Likelihood2DPlot(
            df,
            color_map={'contour.1_sigma': 'black',
                       'contour.2_sigma': 'gray'},
            styles={'bestfit': {'markersize': 25}},
        ).draw('mu', 'k')
    """

    DOF: int = 2

    COLOR_CYCLE: str = 'default'

    STYLES: dict[str, Any] = {
        'polygon': {
            'fill': True,
            'hatch': '/',
            'alpha': 0.5,
            'color': 'gray'
        },
        'bestfit': {
            'marker': '*',
            'linewidth': 0,
            'markersize': 20,
            'markeredgecolor': 'black'
        },
        'contourf': {
            'extend': 'min'
        },
        'pcolormesh': {
            'cmap': 'GnBu'
        },
        # each position past the first draws its contours with its own
        # dashes, so a comparison is not read from color alone
        'dataset_2.contour': {
            'linestyles': '--'
        },
        'dataset_3.contour': {
            'linestyles': '-.'
        }
    }

    # Contour artist names are domain atoms and cannot also name targets;
    # the positional domains name a dataset by its drawing position, so a
    # dataset of that shape would take the colors of whichever draws there.
    RESERVED_NAMES = frozenset({'contour', 'contourf', r'dataset_\d+'})

    COLOR_MAP: dict[str, str] = {
        'bestfit': '#E9F1DF',
        '1_sigma': 'hh:darkblue',
        '2_sigma': '#F2385A',
        '3_sigma': '#FDC536',
        '0p68_CL': 'hh:darkblue',
        '0p95_CL': '#F2385A',
        '0p99_CL': '#FDC536',
        'contour.1_sigma': '#000000',
        'contour.2_sigma': '#F2385A',
        'contourf.1_sigma': '#4AD9D9',
        'contourf.2_sigma': '#FDC536',
        # overlaid scans are told apart by drawing position: the second
        # takes the 'dataset_2' colors, the third 'dataset_3'. A dataset
        # resolves against its own name first, then its position, then the
        # bare key, so the first position is left to the keys above and an
        # override of one still reaches it. Within a position each level
        # keeps its own hue, distinct from the first dataset's black, red
        # and gold. A dataset past the last position warns.
        'dataset_2.contour.1_sigma': '#5790FC',
        'dataset_2.contour.2_sigma': '#7A21DD',
        'dataset_2.contour.3_sigma': '#9C9CA1',
        'dataset_2.contour.0p68_CL': '#5790FC',
        'dataset_2.contour.0p95_CL': '#7A21DD',
        'dataset_2.contour.0p99_CL': '#9C9CA1',
        'dataset_2.bestfit': '#ABC8FE',
        'dataset_3.contour.1_sigma': '#F89C20',
        'dataset_3.contour.2_sigma': '#964A8B',
        'dataset_3.contour.3_sigma': '#A96B59',
        'dataset_3.contour.0p68_CL': '#F89C20',
        'dataset_3.contour.0p95_CL': '#964A8B',
        'dataset_3.contour.0p99_CL': '#A96B59',
        'dataset_3.bestfit': '#DEC8F6',
    }

    LABEL_MAP: dict[str, str] = {
        'confidence_level': '%(level_percent).0f%% CL',
        'sigma_level': r'%(level).0g $\sigma$',
        # a template filled with the fitted point (the placeholder syntax
        # is documented in docs/plotting/label-templates.md)
        'bestfit': 'Best fit (%(x).2f, %(y).2f)',
        'nan_region': 'Nan NLL region',
    }

    CONFIG: dict[str, Any] = {
        'interpolation': 'cubic',
        'num_grid_points': 500,
        'level_key': {
            'confidence_level': '{level_str}_CL',
            'sigma_level': '{level_str}_sigma',
        },
        'remove_nan_points_within_distance': None,
        'shade_nan_points': False,
        'alphashape_alpha': 0.1,
        'distinct_colors': False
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
        template: Optional[Union[dict[str, Any], str]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = 'INFO',
    ) -> None:
        """
        Initialize Likelihood2DPlot.

        Parameters
        ----------
        data : pandas.DataFrame or dict of (str, pandas.DataFrame)
            Likelihood scan data. Either a single DataFrame or a dictionary
            mapping dataset names to DataFrames.
        color_map : dict, optional
            Color overrides. A key for a contour level takes one of
            three forms:
            ``<level>`` colors that level in every dataset and element
            (``'1_sigma'``, ``'0p95_CL'``, ...);
            ``<element>.<level>`` colors the level as drawn by one
            element only (``'contour.1_sigma'`` the 1-sigma line,
            ``'contourf.2_sigma'`` the 2-sigma filled region);
            ``<dataset>.<element>.<level>`` colors it for one dataset
            only, by its name (``'obs.contour.1_sigma'``) or by the
            order it is drawn in — ``'dataset_2.contour.1_sigma'``
            colors whichever dataset is drawn second. Of several
            entries for one contour level, the entry naming more of
            dataset, element and level applies:
            ``'obs.contour.1_sigma'`` overrides ``'contour.1_sigma'``,
            which overrides ``'1_sigma'``; and for the dataset drawn
            second, an entry with its name overrides one with
            ``dataset_2``. The best-fit marker takes its color from the
            ``'bestfit'`` entry, or from ``'<dataset>.bestfit'`` for
            one dataset alone. The class presets the line and fill
            colors of the 1- and 2-sigma levels, and the colors the
            second and third drawn datasets take in a comparison; a
            level with no entry takes the next color of the color
            cycle.
        color_cycle : ColormapType, optional
            The color cycle: the sequence of colors handed out, in
            order, to objects no ``color_map`` entry colors. Takes a
            list of colors, a colormap, or a colormap name.
        color_cycle_map : dict, optional
            Color cycles for one part of the plot each, in the same
            forms as `color_cycle`, keyed by element, by dataset, or by
            ``'<dataset>.<element>'``; anything without an entry uses
            `color_cycle`.
        label_map : dict, optional
            Display label overrides. ``<level>`` relabels a contour
            level's legend entry; ``<dataset>.<level>`` relabels it for
            one dataset only and overrides the bare form
            (``{'obs.1_sigma': '1 sigma (observed)'}``, shown through
            an explicit ``legend_order``). Beyond the levels, entries
            hold the templates of the generated texts (placeholder
            syntax in docs/plotting/label-templates.md):
            ``confidence_level`` / ``sigma_level`` for the level legend
            entries, ``bestfit`` for the best-fit marker (filled with
            the fitted point, ``'Best fit (%(x).2f, %(y).2f)'`` by
            default) and ``nan_region`` for the shaded no-value
            regions.
        styles : dict or str, optional
            Global styles for the plot elements. The contour lines are
            styled through the ``'contour'`` entry, the filled levels
            through ``'contourf'``, the likelihood surface through
            ``'pcolormesh'``, the scanned points through ``'scatter'``,
            the best-fit marker through ``'bestfit'`` and the shaded
            no-value regions through ``'polygon'``. Prefixing an entry
            with a dataset name, or with the ``dataset_2`` form for
            whichever dataset is drawn second, styles that dataset's
            element alone (``'obs.contour'``, ``'dataset_2.contour'``).
            The class presets two such entries: ``'dataset_2.contour'``
            draws the second dataset's contour lines dashed, and
            ``'dataset_3.contour'`` the third's dash-dotted. See
            :attr:`Likelihood2DPlot.STYLES` for the defaults.
        styles_map : dict, optional
            Per-dataset style overrides, merged over `styles`.
        config : dict, optional
            Plot configuration overrides:

            - ``interpolation``: the method the scan points are
              interpolated onto the drawing grid with (``'cubic'`` by
              default); None pivots the raw points into a grid instead,
              for scans already sampled on one.
            - ``num_grid_points``: the number of grid points per axis
              the interpolation produces (500 by default).
            - ``remove_nan_points_within_distance``: also blank
              interpolated values within this distance of a region
              where the scan has no value (None by default).
            - ``shade_nan_points``: draw a shaded outline around each
              region where the scan has no value (False by default;
              needs the optional alphashape package).
            - ``alphashape_alpha``: how tightly those outlines follow
              the no-value points, larger values hugging them more
              closely (0.1 by default).
            - ``distinct_colors``: skip level colors already used by
              another level instead of repeating them (False by
              default).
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
        self.nan_shapes = {}
        self.contour_shapes = {}
        super().__init__(
            data=data,
            color_map=color_map,
            color_cycle=color_cycle,
            color_cycle_map=color_cycle_map,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            config=config,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity,
        )

    def reset_metadata(self) -> None:
        """Reset plot metadata including NaN shapes."""
        super().reset_metadata()
        self.nan_shapes = {}
        self.contour_shapes = {}

    def _get_color_for_level(
        self,
        target: Optional[str],
        artist: str,
        key: str,
        used_colors: list[str],
        default_colors: list[str],
        color_index: int,
        position: Optional[str] = None
    ) -> tuple[str, int]:
        """Get the color of one contour level.

        The color map is consulted first, then the color cycle: a level
        no entry addresses takes the next cycle color.

        Parameters
        ----------
        target : Optional[str]
            The dataset whose level is being colored, as its styling
            domain; None for the unnamed dataset of single-frame data.
        artist : str
            The artist drawing the level ('contour' or 'contourf'). It
            leads the lookup domain, so the map is consulted at
            ``<target>.<artist>.<key>`` down to ``<artist>.<key>``.
        key : str
            The level's color key, e.g. '1_sigma' or '0p95_CL'.
        used_colors : List[str]
            Colors already given to this artist's other levels. Under the
            'distinct_colors' config a mapped color already in this list
            is passed over, so two levels do not merge into one color;
            the caller appends each returned color.
        default_colors : List[str]
            The color cycle serving as the fallback pool.
        color_index : int
            The next fallback slot to consume. It advances only when the
            cycle is used, and the caller threads the returned value
            through every level, artist and dataset, so one draw consumes
            the cycle in order. Past the end of the pool the colors
            recycle with a warning.
        position : Optional[str], default None
            The drawing-position domain ('dataset_2') of a dataset after
            the first of a comparison. The dataset is then the first
            candidate and its position the second, so an entry naming the
            dataset outranks the position's, which in turn outranks the
            bare key.

        Returns
        -------
        Tuple[str, int]
            The level's color, and the `color_index` to pass to the next
            call.
        """
        distinct_colors = self.config['distinct_colors']
        domain = self.color_map.format(target, artist)
        if position is not None:
            domain = (domain, self.color_map.format(position, artist))
        for _, color in self.color_map.iter_target_items(key, domain):
            if (color not in used_colors) or (not distinct_colors):
                return color, color_index

        if color_index >= len(default_colors):
            self.stdout.warning(
                'Number of colors required exceeds available colors. Recycling colors.'
            )
        color = default_colors[color_index % len(default_colors)]
        return color, color_index + 1

    DATASET_ELEMENTS = ('colormesh', 'contour', 'contourf', 'scatter',
                        'bestfit')

    # what a dataset draws when the elements selection does not say:
    # the default of draw's elements option, and the selection of a
    # dataset a dictionary form omits
    DEFAULT_DATASET_ELEMENTS = ('contour', 'bestfit')

    def _resolve_drawn_elements(
        self,
        elements: Union[str, Sequence[str], dict[str, Union[str, Sequence[str]]]],
        names: list[Optional[str]]
    ) -> dict[Optional[str], set[str]]:
        """The elements each dataset draws, from the `elements` selection.

        Parameters
        ----------
        elements : str, sequence of str, dict, or None
            The selection as `draw` takes it, ``None`` meaning the class
            default (``DEFAULT_DATASET_ELEMENTS``): a name or a sequence of
            names applies to every dataset, while a dictionary keyed by
            dataset name selects per dataset, a dataset it does not name
            keeping the default selection. An element outside
            ``DATASET_ELEMENTS``, or a dictionary key that is not a drawn
            dataset, is refused.
        names : list of Optional[str]
            The datasets being drawn, in drawing order — the resolved
            `datasets` selection of `draw` (``[None]`` for the unnamed
            dataset of single-frame data). These are the keys of the
            result and the names a dictionary selection may use.

        Returns
        -------
        Dict[Optional[str], Set[str]]
            The elements to draw, per dataset.
        """
        def as_set(value: Union[str, Sequence[str]], owner: str) -> set[str]:
            selected = {value} if isinstance(value, str) else set(value)
            unknown = selected.difference(self.DATASET_ELEMENTS)
            if unknown:
                raise ValueError(
                    f"unknown element(s) {sorted(unknown)} in the elements "
                    f"selection{owner}; the dataset elements are "
                    f"{self.DATASET_ELEMENTS}."
                )
            return selected

        if elements is None:
            elements = self.DEFAULT_DATASET_ELEMENTS
        if not isinstance(elements, dict):
            shared = as_set(elements, '')
            return {name: set(shared) for name in names}

        unknown = set(elements).difference(names)
        if unknown:
            raise ValueError(
                f"the elements selection names dataset(s) not being drawn: "
                f"{sorted(map(str, unknown))}; drawn: "
                f"{[str(name) for name in names]}."
            )
        default = as_set(self.DEFAULT_DATASET_ELEMENTS, '')
        return {
            name: (as_set(elements[name], f' for {name!r}')
                   if name in elements else set(default))
            for name in names
        }

    def _level_color_scoped(
        self,
        key: str,
        name: Optional[str],
        position: str
    ) -> bool:
        """Whether an entry scoped to the dataset or its position colors
        the contour level `key`.

        Follows the level-color cascade: the first value-bearing scope
        decides, and an entry that also addresses the dataset-independent
        ``contour.<key>`` target does not count as scoped. The draw
        warning rests on this: a dataset none of whose drawn levels are
        scoped repeats the first dataset's colors.

        Parameters
        ----------
        key : str
            The level's color key, e.g. '1_sigma' or '0p95_CL'.
        name : Optional[str]
            The dataset, as its styling domain; None for the unnamed
            dataset of single-frame data, which no entry can scope.
        position : str
            The dataset's drawing-position domain, e.g. 'dataset_2'.

        Returns
        -------
        bool
            True when an entry naming the dataset or its position
            colors the level.

        Examples
        --------
        With the class defaults, the second position's levels are scoped
        by the class entries while a fourth dataset only reaches the bare
        key, which is what makes it warn::

            self._level_color_scoped('1_sigma', 'b', 'dataset_2')  # True
            self._level_color_scoped('1_sigma', 'd', 'dataset_4')  # False

        An entry naming the dataset scopes it wherever it is drawn: with
        ``color_map={'d.contour.1_sigma': 'green'}`` the second call
        above returns True.
        """
        candidates = tuple(
            self.color_map.format(domain, 'contour')
            for domain in (name, position) if domain
        )
        if not candidates:
            return False
        base = self.color_map.format('contour', key)
        for scope, _ in self.color_map.iter_target_items(key, candidates):
            return not self.color_map.scope_matches(base, scope)
        return False

    def resolve_target_styles(self, **kwargs) -> dict[str, dict[str, Any]]:
        """Resolve styles for targets with level-specific colors.

        In a comparison a dataset after the first resolves against its own
        name first and its drawing position second, so an entry naming the
        dataset outranks the position's, which outranks the bare key."""
        level_specs = kwargs.pop('level_specs', {})
        if level_specs:
            contour_levels = [spec['chi2'] for spec in level_specs.values()]
        else:
            contour_levels = None

        names = list(kwargs.get('targets') or [])
        positions = self._target_positions(names)
        target_styles = super().resolve_target_styles(contour_levels=contour_levels, **kwargs)
        # a dataset after the first resolves its contour styles against its
        # own name and its drawing position as alias candidates: name over
        # position over bare
        for name, position in positions.items():
            if not position:
                continue
            for artist in ('contour', 'contourf'):
                if artist not in target_styles.get(name, {}):
                    continue
                target_styles[name][artist] = self.get_target_styles(
                    artist, (name, position))
        # without level specifications there are no level contours to color
        if not level_specs:
            return target_styles

        default_colors = self.get_colors()
        color_index = 0

        for target, styles in target_styles.items():
            for artist in ['contour', 'contourf']:
                if artist not in styles or 'colors' in styles[artist]:
                    continue

                colors = []
                for key in level_specs:
                    color, color_index = self._get_color_for_level(
                        target, artist, key, colors,
                        default_colors, color_index,
                        position=positions.get(target)
                    )
                    colors.append(color)

                styles[artist]['colors'] = colors
                styles[artist].pop('cmap', None)

            contourf = styles.get('contourf')
            if contourf and len(contourf.get('levels') or []) == 1:
                # matplotlib requires at least two levels for a filled
                # contour, so the single level is closed with +inf. The
                # class's 'min' extension (STYLES) paints the region inside
                # the level with the first color; the artificial
                # [level, +inf) band then covers everything outside the
                # contour and must not show, so it always gets a fully
                # transparent color (only its zero alpha matters - the RGB
                # never renders). One color fills the one real band: extra
                # user-provided colors have no band to take and are
                # dropped. The alpha option is folded into the fill colors,
                # since as a kwarg it would repaint the transparent band.
                alpha = contourf.pop('alpha', None)
                colors = contourf['colors']
                if isinstance(colors, str):
                    colors = [colors]
                colors = [to_rgba(color, alpha) for color in colors[:1]]
                contourf['colors'] = colors + [(0, 0, 0, 0)]
                contourf['levels'] = list(contourf['levels']) + [np.inf]

        return target_styles

    def get_bestfit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray
    ) -> tuple[float, float, float]:
        """Find the point of minimum likelihood."""
        mask = (~np.isnan(z)) & (z >= 0.)
        x, y, z = x[mask], y[mask], z[mask]
        X, Y, Z = self.get_interp_data(x, y, z)
        X, Y, Z = X.flatten(), Y.flatten(), Z.flatten()
        # the interpolated grid can carry NaN (e.g. outside the convex hull
        # of the samples) even after the input mask
        if np.all(np.isnan(Z)):
            raise ValueError(
                'cannot locate the bestfit: the interpolated likelihood '
                'values are all NaN'
            )
        bestfit_idx = np.nanargmin(Z)
        return X[bestfit_idx], Y[bestfit_idx], Z[bestfit_idx]

    def _remove_points_near_shapes(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        shapes: list[Any],
        distance: float
    ) -> np.ndarray:
        """Remove points within distance of NaN shapes."""
        from shapely import Point

        XY = np.column_stack((X.ravel(), Y.ravel()))
        mask = np.full(XY.shape[0], False)

        for shape in shapes:
            x_ext, y_ext = shape.exterior.coords.xy
            min_x, max_x = np.min(x_ext) - distance, np.max(x_ext) + distance
            min_y, max_y = np.min(y_ext) - distance, np.max(y_ext) + distance
            # only focus on points within the largest box formed by the convex hull + distance
            box_mask = (((XY[:, 0] > min_x) & (XY[:, 0] < max_x)) &
                       ((XY[:, 1] > min_y) & (XY[:, 1] < max_y)))
            points_in_box = XY[box_mask]
            # remove points inside the polygon
            inside_mask = np.array([shape.contains(Point(xy)) for xy in points_in_box])
            points_outside = points_in_box[~inside_mask]
            # remove points within distance d of the polygon
            near_mask = np.array([
                shape.exterior.distance(Point(xy)) < distance
                for xy in points_outside
            ])

            box_indices = np.arange(mask.shape[0])[box_mask]
            mask[box_indices[inside_mask]] = True
            outside_indices = box_indices[~inside_mask]
            mask[outside_indices[near_mask]] = True

        Z_new = Z.copy()
        Z_new[mask.reshape(Z.shape)] = np.nan
        return Z_new

    def get_interp_data(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        domain: Optional[str] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get interpolated data handling NaN regions.

        The shapes of any NaN regions are stored in ``nan_shapes`` under
        `domain`, the name of the dataset the data belongs to.
        """
        X, Y, Z = super().get_interp_data(x, y, z)

        distance = self.config.get('remove_nan_points_within_distance')
        shade_nan_points = self.config.get('shade_nan_points', False)
        if distance or shade_nan_points:
            alpha = self.config.get('alphashape_alpha', 2)
            nan_shapes = get_nan_shapes(x, y, z, alpha=alpha)
            # only a NaN-carrying computation stores: the bestfit search
            # re-interpolates NaN-masked data through this method, and an
            # empty result must not displace the shapes of the full data
            if nan_shapes:
                self.nan_shapes[domain] = nan_shapes
        else:
            nan_shapes = None

        if distance and nan_shapes:
            Z = self._remove_points_near_shapes(X, Y, Z, nan_shapes, distance)

        return X, Y, Z

    def select_colorbar_target(self, handles: dict[str, Any]) -> Optional[Any]:
        """Select target for colorbar from available handles."""
        return handles.get('pcm')

    def _get_contour_styles(
        self,
        domain: Optional[str],
        artist: str
    ) -> dict[str, Any]:
        """Get styles for specified contour artist."""
        handle = self.get_handle(self.legend_data.format(domain, artist))
        if handle:
            return {
                'facecolors': handle.get_facecolor(),
                'edgecolors': handle.get_edgecolor(),
                'linestyles': getattr(handle, 'linestyles', '-'),
                'linewidths': handle.get_linewidth(),
                'hatches': getattr(handle, 'hatches', None)
            }
        return {}

    def create_custom_handles(
        self,
        level_specs: Optional[dict[str, dict[str, Any]]] = None,
        domain: Optional[str] = None
    ) -> None:
        """Create custom legend handles for contours."""
        if not level_specs:
            return

        handles = {}
        contour_styles = self._get_contour_styles(domain, 'contour')
        contourf_styles = self._get_contour_styles(domain, 'contourf')

        def get_style(style_dict: dict[str, Any], key: str, idx: int) -> Any:
            value = style_dict.get(key)
            if isinstance(value, ARRAY_TYPES):
                return value[idx] if len(value) > idx else value[0]
            return value

        for i, (key, spec) in enumerate(level_specs.items()):
            hatch = get_style(contourf_styles, 'hatches', i)
            kwargs = {'hatch': hatch} if hatch else {}
            if contour_styles and contourf_styles:
                handle = Rectangle((0, 0), 1, 1,
                    label=spec['label'],
                    edgecolor=get_style(contour_styles, 'edgecolors', i),
                    facecolor=get_style(contourf_styles, 'facecolors', i),
                    linestyle=get_style(contour_styles, 'linestyles', i),
                    linewidth=get_style(contour_styles, 'linewidths', i),
                    **kwargs,
                )
            elif contour_styles:
                handle = Line2D([0], [0],
                    label=spec['label'],
                    color=get_style(contour_styles, 'edgecolors', i),
                    linestyle=get_style(contour_styles, 'linestyles', i)
                )
            elif contourf_styles:
                handle = Rectangle((0, 0), 1, 1,
                    label=spec['label'],
                    facecolor=get_style(contourf_styles, 'facecolors', i),
                    **kwargs,
                )
            else:
                continue
            handles[key] = handle

        # a label_map entry addressing the level (bare, or dataset-scoped
        # like 'run2.1_sigma') overrides the level's template label; None
        # falls back to the label on the handle
        labels = {key: self.get_target_label(key, domain) for key in handles}
        self.update_legend_handles(handles, domain=domain, globalize=True,
                                   labels=labels)

    def draw_bestfit(
        self,
        ax: Axes,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        styles: Optional[dict[str, Any]] = None,
        domain: Optional[str] = None,
        position: Optional[str] = None
    ) -> None:
        """Draw best fit point (minimum likelihood).

        The dataset is the first candidate and its drawing position the
        second, so an entry naming the dataset outranks the position's."""
        target = (domain, position) if position else domain
        styles = mp.concat(
            (self.get_target_styles('bestfit', target), styles), copy=True)
        color = self.get_target_color('bestfit', target)
        if color is not None:
            styles['color'] = color
        bestfit_x, bestfit_y, bestfit_z = self.get_bestfit(x, y, z)

        bestfit_label = self.get_target_label(
            'bestfit', domain, values={'x': bestfit_x, 'y': bestfit_y})
        if bestfit_label:
            styles['label'] = remove_neg_zero(bestfit_label)

        handle, = ax.plot(bestfit_x, bestfit_y, **styles)
        self.update_legend_handles({'bestfit': handle}, domain=domain,
                                   globalize=True)

    def draw_nan_shapes(
        self,
        ax: Axes,
        shapes: list[Any],
        styles: Optional[dict[str, Any]] = None,
        domain: Optional[str] = None
    ) -> None:
        """Draw shapes around NaN regions."""
        if not shapes:
            return

        styles = mp.concat((self.get_target_styles('polygon', domain), styles), copy=True)
        label = self.get_target_label('nan_region', domain)
        if label:
            styles['label'] = label

        handle = None
        for shape in shapes:
            x, y = shape.exterior.coords.xy
            xy = np.column_stack((np.array(x).ravel(), np.array(y).ravel()))
            polygon = Polygon(xy, **styles)
            ax.add_patch(polygon)
            if handle is None:
                handle = polygon

        if handle is not None:
            self.update_legend_handles({'nan_shape': handle}, domain=domain)

    def draw_single_data(
        self,
        ax: Axes,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        zlabel: Optional[str] = r"$-2\Delta ln(L)$",
        draw_colormesh: bool = True,
        draw_contour: bool = False,
        draw_contourf: bool = False,
        draw_clabel: bool = False,
        draw_scatter: bool = False,
        draw_colorbar: bool = True,
        draw_bestfit: bool = True,
        styles: Optional[dict[str, Any]] = None,
        level_specs: Optional[dict[str, dict[str, Any]]] = None,
        domain: Optional[str] = None,
        position: Optional[str] = None,
    ) -> None:
        """Draw single dataset with all components."""
        styles = styles or {}
        super().draw_single_data(
            ax=ax,
            x=x,
            y=y,
            z=z,
            zlabel=zlabel,
            draw_colormesh=draw_colormesh,
            draw_contour=draw_contour,
            draw_contourf=draw_contourf,
            draw_clabel=draw_clabel,
            draw_scatter=draw_scatter,
            draw_colorbar=draw_colorbar,
            styles=styles,
            domain=domain
        )

        self.create_custom_handles(level_specs=level_specs, domain=domain)

        if draw_bestfit:
            self.draw_bestfit(ax, x, y, z, styles=styles.get('bestfit'),
                              domain=domain, position=position)

        if self.config['shade_nan_points']:
            self.draw_nan_shapes(
                ax,
                self.nan_shapes.get(domain),
                styles=styles.get('polygon'),
                domain=domain
            )

    def draw(
        self,
        xattrib: str,
        yattrib: str,
        zattrib: str = 'qmu',
        datasets: Optional[list[str]] = None,
        colorbar_targets: Optional[list[str]] = None,
        legend_order: Optional[list[str]] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        zlabel: Optional[str] = r"$-2\Delta ln(L)$",
        title: Optional[str] = None,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        zmax: Optional[float] = None,
        logx: bool = False,
        logy: bool = False,
        norm: Optional[Any] = None,
        cmap: Optional[str] = None,
        elements: Optional[Union[str, Sequence[str],
                           dict[str, Union[str, Sequence[str]]]]] = None,
        draw_clabel: bool = False,
        draw_colorbar: bool = True,
        sigma_levels: Optional[tuple[float, ...]] = (1, 2),
        confidence_levels: Optional[tuple[float, ...]] = None
    ) -> Axes:
        r"""
        Draw 2D likelihood plot.

        Parameters
        ----------
        xattrib : str
            Column name for x values
        yattrib : str
            Column name for y values
        zattrib : str, default 'qmu'
            Column name for likelihood values
        datasets : Optional[List[str]], default None
            The datasets to draw, by name; None draws every dataset
        colorbar_targets : Optional[List[str]], default None
            The datasets to draw colorbars for, by name; None draws one
            for every drawn dataset
        legend_order : Optional[List[str]], default None
            Custom order for legend entries
        xlabel, ylabel : Optional[str], default None
            Axis labels
        zlabel : Optional[str], default ``'$-2\Delta ln(L)$'``
            Colorbar label for the likelihood values
        title : Optional[str], default None
            Plot title
        ymin, ymax : Optional[float], default None
            Y-axis limits
        xmin, xmax : Optional[float], default None
            X-axis limits
        zmax : Optional[float], default None
            Maximum z value for normalization
        logx, logy : bool, default False
            Use logarithmic scale for axes
        norm : Optional[Any], default None
            Custom normalization for colormap
        cmap : Optional[str], default None
            Colormap name; an explicit value overrides the styles entry
            (the class styles supply 'GnBu')
        elements : str, sequence of str or dict, optional
            The per-dataset elements to draw, out of 'colormesh', 'contour',
            'contourf', 'scatter' and 'bestfit'. The default is the class's
            :attr:`DEFAULT_DATASET_ELEMENTS`, ``('contour', 'bestfit')``. A name or a sequence of
            names draws those elements for every dataset::

                elements='contour'
                elements=('contour', 'contourf', 'bestfit')

            A dictionary keyed by dataset name selects per dataset; a
            dataset it does not name keeps the default::

                elements={'nominal': ('contour', 'contourf', 'bestfit'),
                          'run2': ('contour',)}

            With no sigma or confidence levels there are no level contours,
            so 'contour' and 'contourf' are dropped from every selection.
        draw_clabel : bool, default False
            Add contour labels
        draw_colorbar : bool, default True
            Draw colorbar
        sigma_levels : Optional[Tuple[float, ...]], default (1, 2)
            Sigma levels to show
        confidence_levels : Optional[Tuple[float, ...]], default None
            Confidence levels to show

        Returns
        -------
        matplotlib.axes.Axes
            The plotted axes

        Raises
        ------
        RuntimeError
            If there are no datasets to draw
        ValueError
            If the dataset selection is invalid or incompatible
            normalization options are specified
        """
        self.reset_metadata()
        ax = self.draw_frame(logx=logx, logy=logy)

        names = self.resolve_datasets(datasets)
        if not names:
            raise RuntimeError('No datasets to draw')

        colorbar_targets = colorbar_targets or list(names)

        if zmax is not None:
            if norm is not None:
                raise ValueError('Cannot specify both zmax and norm')
            norm = Normalize(vmin=0, vmax=zmax)

        if norm is None:
            norm = self.get_global_norm(zattrib, datasets)

        level_specs = self.get_level_specs(
            sigma_levels=sigma_levels,
            confidence_levels=confidence_levels
        )
        drawn_elements = self._resolve_drawn_elements(elements, names)
        if not level_specs:
            # with no sigma or confidence levels there are no level contours
            # to draw; the colormesh and scatter components are unaffected
            for selection in drawn_elements.values():
                selection.discard('contour')
                selection.discard('contourf')

        target_styles = self.resolve_target_styles(
            targets=names,
            norm=norm,
            cmap=cmap,
            level_specs=level_specs
        )

        positions = self._target_positions(names)
        # a position past the last one the class colors would repeat the
        # first dataset's colors, which the positions exist to prevent
        unmapped_positions: list[str] = []
        for name in names:
            data = self.get_dataset(name, copy=False)
            x = data[xattrib].values
            y = data[yattrib].values
            z = data[zattrib].values

            target_draw_colorbar = draw_colorbar and name in colorbar_targets
            position = positions[name]
            selection = drawn_elements[name]
            if (position and level_specs
                    and ({'contour', 'contourf'} & selection)
                    and any(not self._level_color_scoped(key, name, position)
                            for key in level_specs)):
                unmapped_positions.append(position)

            self.draw_single_data(
                ax, x, y, z,
                zlabel=zlabel,
                draw_colormesh='colormesh' in selection,
                draw_contour='contour' in selection,
                draw_contourf='contourf' in selection,
                draw_scatter='scatter' in selection,
                draw_clabel=draw_clabel,
                draw_colorbar=target_draw_colorbar,
                draw_bestfit='bestfit' in selection,
                styles=target_styles[name],
                level_specs=level_specs,
                domain=name,
                position=position
            )

        if unmapped_positions:
            wanted = ', '.join(
                f"'{position}.contour.<level>'"
                for position in unmapped_positions)
            self.stdout.warning(
                f'No color entries for {wanted}, so these datasets repeat '
                'the colors of the first; add the entries to color_map to '
                'tell them apart.'
            )

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel, title=title)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
        self.finalize()

        if self.config['draw_legend']:
            self.draw_legend(ax, targets=legend_order)

        return ax
