from typing import Optional, Union

import numpy as np
import pandas as pd
from matplotlib.path import Path

from quickstats import mappings as mp
from quickstats.core.scopes import scope_applies_to
from quickstats.plots import AbstractPlot
from quickstats.plots.artists import Point
from quickstats.plots.core import DataFormat, as_dataframe
from quickstats.utils.common_utils import combine_dict
from quickstats.plots.limit_schema import DEFAULT_LIMIT_COLUMN_MAP
from quickstats.plots.template import create_transform

class UpperLimit3DPlot(AbstractPlot):
    r"""
    Plot exclusion contours on the plane of two scan parameters — in
    the typical use case, the 95% CL exclusion of a signal over two
    coupling modifiers.

    The limits, given per scanned point, are interpolated onto a
    regular grid and compared against a theory prediction on that
    grid; a point is excluded where the prediction exceeds the limit.
    The plot draws the expected and observed exclusion contours and
    fills the one- and two-sigma bands around the expected one.
    Several datasets overlay on the same axes for comparison, and a
    marker (e.g. the SM point) is added with :meth:`add_highlight`.

    Examples
    --------
    Limits scanned over a grid of two coupling modifiers, in the
    column layout quickstats writes ('0' the expected limit,
    '-2'/'-1'/'1'/'2' the band edges, 'obs' the observed limit),
    compared against a theory prediction sampled on the interpolation
    grid (here 30 points per axis)::

        kl, k2v = np.meshgrid(np.linspace(-2, 6, 11),
                              np.linspace(-1, 3, 11))
        df = pd.DataFrame({'klambda': kl.ravel(), 'k2v': k2v.ravel()})
        for column, factor in [('0', 1.0), ('-1', 0.8), ('1', 1.2),
                               ('-2', 0.65), ('2', 1.4), ('obs', 1.05)]:
            df[column] = 2.5 * factor
        xg, yg = UpperLimit3DPlot.get_grid((-2, 6), (-1, 3), 30)
        theory = 0.5 + 5.0 * (xg + 2) / 8
        UpperLimit3DPlot(df, num_grid_points=30).draw(
            'klambda', 'k2v', theory_grid=theory,
            xlabel=r'$\kappa_\lambda$', ylabel=r'$\kappa_{2V}$')

    The SM point highlighted, with lines drawn through it and the
    two-sigma band hatched on its own::

        plot = UpperLimit3DPlot(df, num_grid_points=30,
                                styles={'2sigma.fill': {'hatch': '//'}})
        plot.add_highlight(1.0, 1.0, label='SM prediction')
        plot.draw('klambda', 'k2v', theory_grid=theory,
                  draw_sm_line=True)

    The constructor options are documented on :meth:`__init__`.
    """

    # a dataset named after a limit line or band would take that object's
    # styles and label, so these names are refused as dataset names
    RESERVED_NAMES = frozenset({
        'expected', 'observed', '1sigma', '2sigma', 'excluded',
        # the positional domains name a dataset by the order it is drawn,
        # so a dataset of that shape would take another's colors
        r'dataset_\d+',
    })

    DATA_FORMAT = DataFormat.ANY
    # the predominant use is one dataset; extra datasets are opt-in
    # comparisons, so a draw of several datasets must name what it wants
    DATASETS_REQUIRED = True

    STYLES = {
        'axis':{
            'tick_bothsides': True
        },
        'sm_line': {
            'color': 'gray',
            'linestyle': '--'
        },
        # highlighted marker (e.g. the SM point); self-contained (resolved
        # without the base 'plot' entry), like UpperLimit2DPlot's
        'highlight.plot': {
            'linewidth': 0,
            'marker': '*',
            'markersize': 20,
            'color': '#E9F1DF',
            'markeredgecolor': 'black'
        },
        'errorbar': {
            "linewidth": 1,
            "markersize": 5,
            "marker": 'o',
        },
        # expected/observed limit lines; linewidth pinned to the matplotlib rc
        # default (the template otherwise supplies 2)
        'plot': {
            'linewidth': 1.5
        },
        'expected.plot': {
            'linestyle': '--',
            'zorder': 2
        },
        'observed.plot': {
            'linestyle': '-',
            'zorder': 2
        },
        # sigma-band fill options; overridable per band ('<band>.fill', e.g.
        # '2sigma.fill'), per dataset ('<dataset>.fill'), or both
        # ('<dataset>.<band>.fill'), the dataset domains being the keys of
        # several datasets. Per-dataset distinctions (a hatch, a transparency)
        # are user-supplied under the dataset-scoped keys; the class declares
        # none, since the dataset names are the caller's.
        'fill': {
            'zorder': 1
        }
    }

    COLOR_MAP = {
        '2sigma': '#FDC536',
        '1sigma': '#4AD9D9',
        'expected': 'k',
        'excluded': 'w',
        'observed': 'k',
        # overlaid datasets are told apart by the order they are drawn: the
        # second takes the 'dataset_2' colors, the third 'dataset_3'. A
        # dataset resolves against its own name first, then its position,
        # then the bare key, so the first position is left to the keys above
        # and a bare override still reaches it. A dataset past the third
        # takes the next color of the color cycle.
        'dataset_2.expected': '#5790FC',
        'dataset_2.observed': '#5790FC',
        'dataset_3.expected': '#7A21DD',
        'dataset_3.observed': '#7A21DD',
    }

    LABEL_MAP = {
        '2sigma': r'Expected limit $\pm 2\sigma$',
        '1sigma': r'Expected limit $\pm 1\sigma$',
        'expected': 'Expected limit (95% CL)',
        'observed': 'Observed limit (95% CL)',
        # default label for the highlight artist, keyed by its default
        # registry name so `add_highlight` resolves it by name; overridable
        # per-name through `label_map`
        'highlight': 'SM prediction'
    }

    # the canonical per-dataset key order of the standard limit objects. With
    # several datasets these keys interleave across the drawn datasets through
    # the domains= expansion in draw(); the registered artists (highlights
    # among them) trail.
    LEGEND_ORDER = ('observed', 'expected', '1sigma', '2sigma')

    # the data column each standard key is read from, declared once in
    # plots/limit_schema.py and shared with the other limit plots. A band is a
    # (lower, upper) pair of column names, a point a single name; the two edges
    # feed this plot's separate upper/lower expectation surfaces. Overridden per
    # key through the column_map option.
    COLUMN_MAP = DEFAULT_LIMIT_COLUMN_MAP

    CONFIG = {
        # box every filled legend entry (the sigma bands) with the
        # 'legend_border' styles
        'polygon_legend_border': True,
        'sm_values': (1.0, 1.0),
    }

    def __init__(self, data,
                 num_grid_points=None,
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict[str, str]]=None,
                 column_map:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 styles_map:Optional[dict]=None,
                 config:Optional[dict]=None,
                 template:Optional[Union[dict, str]]=None,
                 figure_index:Optional[int]=None,
                 verbosity:Union[int, str]='INFO'):
        """
        Parameters
        ----------
        data : pandas.DataFrame or dict of (str, pandas.DataFrame)
            Upper limit data over a 2D parameter grid: the expected limit
            in column '0', the sigma bands in '-2', '-1', '1', '2', and
            optionally the observed limit in 'obs' (rename the columns
            through `column_map`). The two scan parameters are columns of
            the data, named per draw as ``draw(x, y)``. A dict maps
            dataset names to DataFrames to overlay, selected with
            ``draw(datasets=...)``; any color, label or style option
            below applies to a single dataset when prefixed with its
            name, e.g. ``{'run2.expected': 'r'}``.
        num_grid_points : int
            Number of interpolation grid points per axis; required before
            drawing.
        color_map : dict, optional
            Color overrides. A key takes one of two forms: ``<key>``
            colors that object everywhere ('2sigma', '1sigma',
            'expected', 'observed', 'excluded'), and ``<dataset>.<key>``
            colors it for one dataset only, by its name
            (``'run2.expected'``) or by the order it is drawn in —
            ``'dataset_2.expected'`` colors whichever dataset is drawn
            second. When two entries apply to the same object, the
            two-part key overrides the bare one, and a dataset's name
            overrides its position in the drawing order. The class
            presets blue and violet expected/observed lines for the
            second and third drawn datasets; a dataset past the third
            takes the next color of the color cycle.
        label_map : dict, optional
            Display label overrides. ``<key>`` relabels an object's
            legend entry ('2sigma', '1sigma', 'expected', 'observed');
            ``<dataset>.<key>`` relabels it for one dataset only and
            overrides the bare form (``{'run2.expected': 'Run 2
            expected'}``, shown through an explicit ``legend_order``).
        column_map : dict, optional
            The data column behind each standard key: a (lower, upper)
            pair of column names for a band, a single name for a line,
            e.g. ``{'observed': 'obs_run2'}``. An entry left out keeps
            its default. See :attr:`UpperLimit3DPlot.COLUMN_MAP`.
        styles : dict or str, optional
            Style overrides. The band fills are styled through the
            ``'fill'`` entry, one band through ``'<band>.fill'``, and one
            dataset's fills through ``'<dataset>.fill'`` - the place for
            a hatch or transparency telling overlaid datasets apart. See
            :attr:`UpperLimit3DPlot.STYLES` for the defaults.
        styles_map : dict, optional
            Per-dataset style overrides, merged over `styles`.
        config : dict, optional
            Plot configuration overrides. See :attr:`UpperLimit3DPlot.CONFIG`.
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
                         styles=styles,
                         styles_map=styles_map,
                         config=config,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)
        self.num_grid_points = num_grid_points

    @staticmethod
    def parse_dataset(data) -> pd.DataFrame:
        """Return a copy of `data`, so the drawn limits are unaffected by
        later edits to the caller's frame."""
        return as_dataframe(data).copy()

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
            The name the marker is styled and labeled under. A
            ``'<name>.plot'`` styles entry or a ``label_map['<name>']``
            label applies to it on top of the ``'highlight.plot'``
            default (a star) and `styles`, even when set after this
            call, since the marker's styles are read when it is drawn.
            Distinct names draw independent markers; re-using a name
            replaces the marker.
        styles : Optional[dict], default None
            Style overrides for the marker (``ax.plot``).
        """
        if not name:
            raise ValueError('`name` must be a non-empty string.')
        override = combine_dict(styles) if styles is not None else None
        artist = Point(x=x, y=y, label=label, base_domain='highlight',
                       styles=override)
        self.add_artist(artist, name=name, overwrite=True)

    @staticmethod
    def get_grid(X_range, Y_range, num_grid_points):
        X_points = np.linspace(*X_range, num_grid_points)
        Y_points = np.linspace(*Y_range, num_grid_points)
        X_grid, Y_grid = np.meshgrid(X_points, Y_points)
        return X_grid, Y_grid

    def return_points(self, paths):
        ''' Get x-y coordinates of contour paths to fill the band colors '''
        if not paths:
            # a contour level the theory surface does not cross has no path
            return None
        out, inn = 0, 1
        segment1_start = paths[0].vertices[0]
        segment1_end = paths[0].vertices[-1]
        try:
            if len(paths) == 2 and (segment1_start != segment1_end).all():
                segment2_start = paths[1].vertices[0]
                segment2_end = paths[1].vertices[-1]
                if np.sum(np.square(segment2_start - segment2_end)) > np.sum(np.square(segment1_start - segment1_end)):
                    out, inn = 1, 0
                return (paths[out].vertices, paths[inn].vertices)
            else:
                return (np.concatenate([i.vertices for i in paths]),)
        except Exception:
            return (np.concatenate([i.vertices for i in paths]),)

    @staticmethod
    def get_level_paths(cp):
        """Get the list of contour paths at each level of a contour set."""
        if not hasattr(cp, 'get_paths'):
            # matplotlib < 3.8
            return [list(collection.get_paths()) for collection in cp.collections]
        level_paths = []
        for path in cp.get_paths():
            vertices, codes = path.vertices, path.codes
            if codes is None:
                level_paths.append([path] if len(vertices) else [])
                continue
            starts = np.flatnonzero(codes == Path.MOVETO)
            ends = np.append(starts[1:], len(vertices))
            level_paths.append([Path(vertices[start:end], codes[start:end])
                                for start, end in zip(starts, ends)])
        return level_paths

    def resolve_fill_styles(self, band:str, domain:Optional[str]=None) -> dict:
        """Return the fill options of one band (`band` is '1sigma',
        '2sigma' or 'excluded'), for the dataset `domain` names when
        several are loaded. Style entries naming the band, the dataset,
        or both win over the general ``'fill'`` entry, in that order."""
        # dotted styles keys live in the styles_map store, keyed by their
        # domain; reading them off self.styles (the null-domain data) finds
        # nothing and silently deadens every override channel
        def domain_entry(scope: str) -> dict:
            return self.styles_map.get(scope, {}).get('fill', {})

        styles = self.get_target_styles('fill')
        styles.update(domain_entry(band))
        if domain is not None:
            styles.update(domain_entry(domain))
            styles.update(domain_entry(f'{domain}.{band}'))
        return styles

    def _resolve_line_color(self, key:str, domain:Optional[str]=None,
                            position:Optional[str]=None,
                            cycle_color=None):
        """
        The color of one dataset's expected or observed limit line.

        The color map is consulted first, the dataset's own name ahead of
        its drawing position (``'<dataset>.<key>'`` over
        ``'dataset_<i>.<key>'``). With `cycle_color` set (a dataset drawn
        after the first of a comparison), a line no dataset- or
        position-scoped entry addresses takes it in place of the standard
        color, so overlaid limit lines stay distinguishable past the
        positions the class colors; without it the standard cascade
        applies.
        """
        target = domain or position
        aliases = (position,) if (domain and position) else ()
        if cycle_color is None:
            return self.get_target_color(
                key,
                target,
                aliases=aliases,
            )
        if target is None:
            return cycle_color
        for scope, color in self.color_map.iter_resolved_items(
            target,
            aliases=aliases,
            domain_suffix=key,
        ):
            if scope_applies_to(
                scope,
                key,
                separator=self.color_map.separator,
            ):
                # a dataset-independent entry: the cycle differentiates
                break
            return color
        return cycle_color

    def plot_bands(self, ax, cp, cp_obs=None,
                   domain:Optional[str]=None,
                   position:Optional[str]=None,
                   cycle_color=None):
        # loop over contour curves
        # assumption: 0,4 = 2sigma outer/inner boundaries; 1,3 = 1sigma outer/inner boundaries; 2 = expectation
        level_paths = self.get_level_paths(cp)

        # a level the theory surface does not cross has no path (or is absent);
        # its points come back None and the band it feeds is skipped below
        def level_points(level_list, index):
            paths = level_list[index] if index < len(level_list) else []
            return self.return_points(paths)

        inner2 = level_points(level_paths, 0)
        inner1 = level_points(level_paths, 1)
        center = level_points(level_paths, 2)
        outer1 = level_points(level_paths, 3)
        outer2 = level_points(level_paths, 4)
        observ = None
        if cp_obs:
            observ = level_points(self.get_level_paths(cp_obs), 0)

        # the sigma bands and the excluded mask belong to the first dataset
        # of a comparison alone: opaque fills painted on fills leave only the
        # last drawn visible, so the datasets after the first are read from
        # their limit lines
        bands = position is None

        styles_2sigma = self.resolve_fill_styles('2sigma', domain)
        styles_1sigma = self.resolve_fill_styles('1sigma', domain)
        # the excluded-region masks take the band alpha but are never hatched
        styles_excluded = self.resolve_fill_styles('excluded', domain)
        styles_excluded.pop('hatch', None)

        # band colors resolve through the color map, scoped to the dataset's
        # domain with fallback to the standard keys
        # setdefault: an explicit facecolor in the fill styles surface wins
        # over the color map
        styles_2sigma.setdefault('facecolor', self.get_target_color('2sigma', domain))
        styles_1sigma.setdefault('facecolor', self.get_target_color('1sigma', domain))
        styles_excluded.setdefault('facecolor', self.get_target_color('excluded', domain))

        # the label goes only on the outer fill of each band
        labeled_2sigma = dict(styles_2sigma)
        labeled_2sigma['label'] = self.get_target_label('2sigma', domain)
        labeled_1sigma = dict(styles_1sigma)
        labeled_1sigma['label'] = self.get_target_label('1sigma', domain)
        # fill outside-in; a band whose level had no path is skipped.
        handle_2sigma = handle_1sigma = handle_expected = handle_observed = None
        if bands and (outer2 is not None):
            handle_2sigma = ax.fill(outer2[0][:,0], outer2[0][:,1],
                                    **labeled_2sigma)
        if bands and (outer1 is not None):
            handle_1sigma = ax.fill(outer1[0][:,0], outer1[0][:,1],
                                    **labeled_1sigma)
        if center is not None:
            expected_target = f'{domain}.expected' if domain else 'expected'
            expected_styles = self.get_target_styles('plot', expected_target)
            expected_styles['color'] = self._resolve_line_color(
                'expected', domain, position, cycle_color)
            expected_styles['label'] = self.get_target_label('expected', domain)
            handle_expected = ax.plot(center[0][:,0], center[0][:,1],
                                      **expected_styles)
        if bands and (inner1 is not None):
            ax.fill(inner1[0][:,0], inner1[0][:,1], **styles_2sigma)
        if bands and (inner2 is not None):
            ax.fill(inner2[0][:,0], inner2[0][:,1], **styles_excluded)
        if bands and (outer2 is not None) and (len(outer2) > 1):
            # the second open path is the excluded (unlabeled) region; it
            # must not overwrite the labeled 2sigma legend handle
            ax.fill(outer2[1][:,0], outer2[1][:,1], **styles_excluded)

        if cp_obs and (observ is not None):
            observed_target = f'{domain}.observed' if domain else 'observed'
            observed_styles = self.get_target_styles('plot', observed_target)
            observed_styles['color'] = self._resolve_line_color(
                'observed', domain, position, cycle_color)
            observed_styles['label'] = self.get_target_label('observed', domain)
            handle_observed = ax.plot(observ[0][:,0], observ[0][:,1],
                                      **observed_styles)

        # register only the bands that were drawn
        handles = {}
        if handle_2sigma is not None:
            handles['2sigma'] = handle_2sigma[0]
        if handle_1sigma is not None:
            handles['1sigma'] = handle_1sigma[0]
        if handle_expected is not None:
            handles['expected'] = handle_expected[0]
        self.update_legend_handles(handles, domain=domain, globalize=True)
        if cp_obs and (handle_observed is not None):
            self.update_legend_handles({'observed': handle_observed[0]},
                                       domain=domain, globalize=True)

    def draw_single_data(self, ax, df, x='klambda', y='k2v', scale_factor=None,
                         theory_grid=None,
                         draw_observed:bool=False,
                         domain:Optional[str]=None,
                         position:Optional[str]=None,
                         cycle_color=None):

        assert(theory_grid.shape == (self.num_grid_points, self.num_grid_points)), '`theory_grid` in draw() fails to have shape of (`self.num_grid_points`, `self.num_grid_points`)'
        assert(not df.isnull().values.any()), 'input dataframe contains NAN'
        if scale_factor is None:
            scale_factor = 1.0

        # Interpolate the limit values onto a 2D grid over the two coupling parameters (e.g. k2v and kl)
        X_range = df[x].min(), df[x].max()
        Y_range = df[y].min(), df[y].max()
        X_grid, Y_grid = UpperLimit3DPlot.get_grid(X_range, Y_range, self.num_grid_points)

        expectation_point_list = {}
        expectation_point_list['points'] = (df[x], df[y])
        # a band's (lower, upper) columns feed the plot's separate lower/upper
        # expectation surfaces: the upper edge is the '<n>sigma' key, the lower
        # the '-<n>sigma' key
        lo_1sigma, hi_1sigma = self.column_map['1sigma']
        lo_2sigma, hi_2sigma = self.column_map['2sigma']
        expectation_point_list['exp'] = df[self.column_map['expected']] * scale_factor
        expectation_point_list['1sigma'] = df[hi_1sigma] * scale_factor
        expectation_point_list['-1sigma'] = df[lo_1sigma] * scale_factor
        expectation_point_list['2sigma'] = df[hi_2sigma] * scale_factor
        expectation_point_list['-2sigma'] = df[lo_2sigma] * scale_factor
        if draw_observed:
            expectation_point_list['obs'] = df[self.column_map['observed']] * scale_factor

        exp_grids = {}
        for i in expectation_point_list.keys():
            if i == 'points':
                continue
            from scipy import interpolate
            exp_grids[i] = interpolate.griddata(expectation_point_list['points'],
                                                expectation_point_list[i], np.stack((X_grid, Y_grid), axis=2))

        # Create a 2D grid of Z-values for the contour plot, arbitrarily assigning:
        #   0.5 within +1 sigma, 1.5 between +1 and +2 sigma, 2.5 outside of 2 sigma;
        #   -0.5 within -1 sigma, -1.5 between -1 and -2 sigma, -2.5 outside of -2 sigma
        Z_grid = np.zeros(theory_grid.shape)
        Z_grid[theory_grid - exp_grids['exp'] >= 0] = 0.5
        Z_grid[theory_grid - exp_grids['exp'] < 0] = -0.5
        Z_grid[theory_grid - exp_grids['1sigma'] > 0] = 1.5
        Z_grid[theory_grid - exp_grids['2sigma'] > 0] = 2.5
        Z_grid[theory_grid - exp_grids['-1sigma'] < 0] = -1.5
        Z_grid[theory_grid - exp_grids['-2sigma'] < 0] = -2.5

        contour_exp = ax.contour(X_grid, Y_grid, Z_grid, levels=[-2, -1, 0, 1, 2], linewidths=2, alpha=0, zorder=0)
        #ax.contourf(X_grid, Y_grid, Z_grid, levels=[-2, -1, 0, 1, 2], linewidths=2, alpha=1, zorder=0, cmap='GnBu')

        if draw_observed:
            Z_grid_obs = np.zeros(theory_grid.shape)
            Z_grid_obs[theory_grid - exp_grids['obs'] >= 0] = 0.5
            Z_grid_obs[theory_grid - exp_grids['obs'] < 0] = -0.5

            contour_obs = ax.contour(X_grid, Y_grid, Z_grid_obs, levels=[0], linewidths=2, alpha=0, zorder=0)

        # Plot 1 and 2 sigma bands
        self.plot_bands(ax, contour_exp,
                        cp_obs=contour_obs if draw_observed else None,
                        domain=domain,
                        position=position,
                        cycle_color=cycle_color)


    def draw(self, x:str, y:str,
             xlabel:Optional[str]=None, ylabel:Optional[str]=None,
             scale_factor:Optional[float]=None,
             theory_grid:Optional[np.ndarray]=None,
             ylim:Optional[tuple[float, float]]=None,
             xlim:Optional[tuple[float, float]]=None,
             datasets:Optional[list[str]]=None,
             draw_observed:bool=True, draw_sm_line:bool=False,
             legend_order:Optional[list[str]]=None):
        """Draw the exclusion contours on the two-parameter plane.

        Parameters
        ----------
        x, y : str
            Data column names of the two scan parameters.
        xlabel, ylabel : str, optional
            Axis labels; not drawn when omitted.
        scale_factor : float, optional
            Scale the limit values by this factor (default 1).
        theory_grid : np.ndarray
            Theory cross-section values on the interpolation grid, shape
            ``(num_grid_points, num_grid_points)``; the limits are
            compared against it to form the exclusion contours.
        ylim, xlim : tuple of float, optional
            Axis ranges.
        datasets : list of str, optional
            The datasets to draw, in order. The first drawn dataset is
            the one whose sigma bands and excluded region are filled;
            the datasets after it draw their expected and observed
            contours as lines — so put the dataset whose bands should
            show first. A single unnamed dataset needs no selection:
            leave this as ``None`` (the default). When several named
            datasets are loaded the selection is required — name the
            ones to draw, e.g. ``datasets=['nominal', 'run2']`` — and a
            color, label or style entry prefixed with a dataset name
            (``'run2.expected'``) then applies to that dataset alone.
            An unknown name raises.
        draw_observed : bool, default True
            Draw the observed exclusion contour.
        draw_sm_line : bool, default False
            Draw lines through the SM point (``config['sm_values']``).
        legend_order : list of str, optional
            Legend entry names, taken verbatim, each entry covering
            every drawn dataset; defaults to the observed limit, the
            expected limit, the one- and two-sigma bands, then any
            added markers.

        Returns
        -------
        Axes
        """
        if self.num_grid_points is None:
            raise ValueError(
                "num_grid_points is required to draw; pass it when constructing "
                "the plot (the interpolation grid resolution per axis)."
            )
        if theory_grid is None:
            raise ValueError(
                "theory_grid is required: pass the theory values on the "
                f"({self.num_grid_points}, {self.num_grid_points}) interpolation "
                "grid; draw() compares them against the limit bands to build the "
                "exclusion contours."
            )
        # validate before the frame exists, so a refused call opens no figure
        drawn = self.resolve_datasets(datasets)

        ax = self.draw_frame()

        positions = self._target_positions(drawn)
        for index, name in enumerate(drawn):
            # a dataset after the first takes the colors of its drawing
            # position; past the positions the class colors, the cycle's
            # next color keeps the lines distinguishable
            cycle_color = self.get_next_color() if index else None
            self.draw_single_data(ax, df=self.get_dataset(name, copy=False),
                                  x=x, y=y,
                                  scale_factor=scale_factor,
                                  theory_grid=theory_grid,
                                  draw_observed=draw_observed,
                                  domain=name,
                                  position=positions[name],
                                  cycle_color=cycle_color)

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel,
                                  xlim=xlim, ylim=ylim)

        if draw_sm_line:
            # zorder assigned on the copy so a user zorder in the sm_line
            # styles cannot collide with the splatted literal; the transform
            # is computed per line and never lives in the styles entry
            sm_line_styles = self.get_target_styles('sm_line')
            sm_line_styles.setdefault('zorder', 2)
            sm_line_styles.pop('transform', None)
            sm_values = self.config['sm_values']
            transform = create_transform(transform_y="axis", transform_x="data")
            ax.vlines(sm_values[0], ymin=0, ymax=1, transform=transform,
                      **sm_line_styles)
            transform = create_transform(transform_x="axis", transform_y="data")
            ax.hlines(sm_values[1], xmin=0, xmax=1, transform=transform,
                      **sm_line_styles)

        # render any framework-registered artists (add_highlight, add_hline,
        # ...) before the legend
        self.finalize()
        # the default legend shows each standard entry once, through the
        # global handles the first drawn dataset provides, with registered
        # artists trailing; a caller overrides it verbatim through
        # `legend_order`, where the dataset-scoped entries
        # ('run2.expected') remain addressable
        if legend_order is not None:
            self.legend_order = list(legend_order)
        self.draw_legend(ax, targets=self.legend_order or None)

        return ax
