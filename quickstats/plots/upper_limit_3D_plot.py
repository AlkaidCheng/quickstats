from typing import Optional, Union

import numpy as np
import matplotlib.patches as patches
from matplotlib.path import Path

from quickstats import mappings as mp
from quickstats.plots import AbstractPlot
from quickstats.plots.artists import Point
from quickstats.plots.core import DataFormat, as_dataframe
from quickstats.utils.common_utils import combine_dict
from quickstats.plots.limit_schema import DEFAULT_LIMIT_COLUMN_MAP
from quickstats.plots.template import create_transform

class UpperLimit3DPlot(AbstractPlot):

    parse_dataset = staticmethod(as_dataframe)
    DATA_FORMAT = DataFormat.SINGLE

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
        # '2sigma.fill'), per dataset ('<domain>.fill'), or both
        # ('<domain>.<band>.fill'). The 'overlaid' domain styles the primary
        # dataset when a secondary dataset is drawn on top of it; the
        # secondary dataset uses its legend domain ('extra_data_1').
        'fill': {
            'zorder': 1
        },
        'overlaid.fill': {
            'hatch': '\\\\\\',
            'alpha': 0.9
        },
        'extra_data_1.fill': {
            'hatch': '///',
            'alpha': 0.8
        }
    }

    COLOR_MAP = {
        '2sigma': '#FDC536',
        '1sigma': '#4AD9D9',
        'expected': 'k',
        'excluded': 'w',
        'observed': 'k',
        # secondary-dataset overrides; keys not listed fall back to the
        # standard colors
        'extra_data_1.expected': 'r',
        'extra_data_1.observed': 'r'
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

    # the canonical per-dataset key order of the standard limit objects. When a
    # secondary dataset is drawn these keys interleave across the two datasets
    # through the domains= expansion in draw(); the registered artists
    # (highlights among them) trail.
    LEGEND_ORDER = ('observed', 'expected', '1sigma', '2sigma')

    # the data column each standard key is read from, declared once in
    # plots/limit_schema.py and shared with the other limit plots. A band is a
    # (lower, upper) pair of column names, a point a single name; the two edges
    # feed this plot's separate upper/lower expectation surfaces. Overridden per
    # key through the column_map option.
    COLUMN_MAP = DEFAULT_LIMIT_COLUMN_MAP

    CONFIG = {
        'sm_values': (1.0, 1.0),
    }

    def __init__(self, data, data_sec=None,
                 num_grid_points=None,
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict[str, str]]=None,
                 column_map:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 styles_map:Optional[dict]=None,
                 config:Optional[dict]=None,
                 analysis_label_options:Optional[Union[dict, str]]='default',
                 template:Optional[Union[dict, str]]=None,
                 figure_index:Optional[int]=None,
                 verbosity:Union[int, str]='INFO'):
        """
        Parameters
        ----------
        data : pandas.DataFrame
            Upper limit data over a 2D parameter grid, with the expected
            limit in column '0', the sigma bands in columns '-2', '-1', '1',
            '2', and optionally the observed limit in column 'obs' (the
            default column layout, remapped through `column_map`).
        data_sec : pandas.DataFrame, optional
            A secondary limit dataset overlaid on the same axis. Its legend
            domain is ``'extra_data_1'``.
        num_grid_points : int
            Number of grid points per axis used for interpolation. Required
            before draw() can be called.
        color_map : dict, optional
            Overrides for the standard colors, keyed by '2sigma', '1sigma',
            'expected', 'excluded' and 'observed'. Colors of the secondary
            dataset are remapped with keys scoped to its legend domain,
            ``'extra_data_1.<key>'``; a key without a domain-scoped entry
            falls back to the standard color.
        label_map : dict, optional
            Overrides for the standard legend labels. The standard keys are
            '2sigma', '1sigma', 'expected' and 'observed'. Labels of the
            secondary dataset are remapped with keys scoped to its legend
            domain, ``'extra_data_1.<key>'`` (e.g.
            ``{'extra_data_1.expected': 'Run 2 expected'}``). A key without a
            domain-scoped entry falls back to the standard label.
        column_map : dict, optional
            Overrides for the data column each standard key is read from,
            keyed by the standard key. A band is given as a (lower, upper)
            pair of column names, a point as a single name (e.g.
            ``{'observed': 'obs_run2'}``). An entry left out keeps its default.
            See :attr:`UpperLimit3DPlot.COLUMN_MAP`.
        styles : dict or str, optional
            Global styles for plot elements. The sigma-band fills are styled
            through the ``'fill'`` entry, overridable per band
            (``'<band>.fill'``, e.g. ``'2sigma.fill'``), per dataset
            (``'<domain>.fill'``), or both (``'<domain>.<band>.fill'``).
            The secondary dataset's domain is ``'extra_data_1'``; the
            ``'overlaid'`` domain styles the primary dataset when a
            secondary dataset is drawn on top of it (by default hatching
            and transparency distinguish the two). See
            :attr:`UpperLimit3DPlot.STYLES` for the defaults.
        styles_map : dict, optional
            Per-domain style overrides, merged over `styles`.
        config : dict, optional
            Plot configuration overrides. See :attr:`UpperLimit3DPlot.CONFIG`.
        analysis_label_options : dict or str, optional
            Options for analysis-label rendering.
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
                         analysis_label_options=analysis_label_options,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)
        # secondary data
        self.data_sec = data_sec

        self.num_grid_points = num_grid_points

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
            The artist's registry name and styling domain. The marker
            resolves at draw time: the ``'highlight.plot'`` kind
            default (a star), then the ``'<name>.plot'`` entry, then
            `styles`. Styles / label_map edits made before ``draw()``
            therefore take effect. Distinct names draw independent
            markers; re-using a name replaces it.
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
        """Get the list of contour paths at each level of a contour set.

        On matplotlib >= 3.8, ``ContourSet.get_paths`` returns a single,
        possibly compound, path per level; split each into its subpaths at
        MOVETO codes to recover the per-level path lists. On older
        matplotlib, fall back to ``ContourSet.collections`` (one line
        collection per level), which provided those lists directly before
        its deprecation in 3.8 and removal in 3.10.
        """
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

    def resolve_fill_styles(self, band:str, styles_domain:Optional[str]=None) -> dict:
        """
        Resolve the fill styles of a sigma band, in increasing precedence:
        ``fill``, ``<band>.fill``, ``<styles_domain>.fill``,
        ``<styles_domain>.<band>.fill``.
        """
        # dotted styles keys live in the styles_map store, keyed by their
        # domain; reading them off self.styles (the null-domain data) finds
        # nothing and silently deadens every override channel
        def domain_entry(domain: str) -> dict:
            return self.styles_map.get(domain, {}).get('fill', {})

        styles = self.get_target_styles('fill')
        styles.update(domain_entry(band))
        if styles_domain is not None:
            styles.update(domain_entry(styles_domain))
            styles.update(domain_entry(f'{styles_domain}.{band}'))
        return styles

    def plot_bands(self, ax, cp, cp_obs=None,
                   styles_domain:Optional[str]=None,
                   domain:Optional[str]=None):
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

        styles_2sigma = self.resolve_fill_styles('2sigma', styles_domain)
        styles_1sigma = self.resolve_fill_styles('1sigma', styles_domain)
        # the excluded-region masks take the band alpha but are never hatched
        styles_excluded = self.resolve_fill_styles('excluded', styles_domain)
        styles_excluded.pop('hatch', None)

        # band colors resolve through the color map, scoped to the dataset's
        # legend domain with fallback to the standard keys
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
        if outer2 is not None:
            handle_2sigma = ax.fill(outer2[0][:,0], outer2[0][:,1],
                                    **labeled_2sigma)
        if outer1 is not None:
            handle_1sigma = ax.fill(outer1[0][:,0], outer1[0][:,1],
                                    **labeled_1sigma)
        if center is not None:
            expected_target = f'{domain}.expected' if domain else 'expected'
            expected_styles = self.get_target_styles('plot', expected_target)
            expected_styles['color'] = self.get_target_color('expected', domain)
            expected_styles['label'] = self.get_target_label('expected', domain)
            handle_expected = ax.plot(center[0][:,0], center[0][:,1],
                                      **expected_styles)
        if inner1 is not None:
            ax.fill(inner1[0][:,0], inner1[0][:,1], **styles_2sigma)
        if inner2 is not None:
            ax.fill(inner2[0][:,0], inner2[0][:,1], **styles_excluded)
        if (outer2 is not None) and (len(outer2) > 1):
            # the second open path is the excluded (unlabelled) region; it
            # must not overwrite the labelled 2sigma legend handle
            ax.fill(outer2[1][:,0], outer2[1][:,1], **styles_excluded)

        if cp_obs and (observ is not None):
            observed_target = f'{domain}.observed' if domain else 'observed'
            observed_styles = self.get_target_styles('plot', observed_target)
            observed_styles['color'] = self.get_target_color('observed', domain)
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
        self.update_legend_handles(handles, domain=domain)
        if cp_obs and (handle_observed is not None):
            self.update_legend_handles({'observed': handle_observed[0]}, domain=domain)

    def draw_single_data(self, ax, df, x='klambda', y='k2v', scale_factor=None,
                         theory_grid=None,
                         draw_observed:bool=False,
                         styles_domain:Optional[str]=None,
                         domain:Optional[str]=None):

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
                        styles_domain=styles_domain,
                        domain=domain)


    def draw(self, x:str, y:str,
             xlabel:Optional[str]=None, ylabel:Optional[str]=None,
             scale_factor:Optional[float]=None,
             theory_grid:Optional[np.ndarray]=None,
             ylim:Optional[tuple[float, float]]=None,
             xlim:Optional[tuple[float, float]]=None,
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
        draw_observed : bool, default True
            Draw the observed exclusion contour.
        draw_sm_line : bool, default False
            Draw lines through the SM point (``config['sm_values']``).
        legend_order : list of str, optional
            Legend entry names, taken verbatim; defaults to the class
            ``LEGEND_ORDER`` with the registered artists trailing.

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
        ax = self.draw_frame()

        if self.data_sec is not None:
            self.draw_single_data(ax, df=self.data_sec, x=x, y=y,
                                  scale_factor=scale_factor,
                                  theory_grid=theory_grid,
                                  draw_observed=draw_observed,
                                  styles_domain='extra_data_1',
                                  domain='extra_data_1')
            primary_styles_domain = 'overlaid'
        else:
            primary_styles_domain = None
        self.draw_single_data(ax, df=self.data, x=x, y=y,
                              scale_factor=scale_factor,
                              theory_grid=theory_grid,
                              draw_observed=draw_observed,
                              styles_domain=primary_styles_domain)

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)

        if ylim is not None:
            ax.set_ylim(*ylim)
        if xlim is not None:
            ax.set_xlim(*xlim)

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

        legend_domains = [None] + (['extra_data_1'] if self.data_sec is not None else [])

        # border for the legend
        border_styles = self.get_target_styles('legend_border')
        border_styles['facecolor'] = 'none'
        border_leg = patches.Rectangle((0, 0), 1, 1, **border_styles)
        for domain in legend_domains:
            self.add_legend_decoration(border_leg, ['1sigma', '2sigma'], domain=domain)

        # render any framework-registered artists (add_highlight, add_hline,
        # ...) before the legend
        self.finalize()
        # the standard keys interleave across datasets via domains=; the
        # registered artists (highlights among them) trail. Targets are given
        # explicitly: domains= would double-expand the domain-qualified
        # secondary keys that the framework's default resolution would append.
        # A caller's legend_order overrides it.
        if legend_order is not None:
            self.legend_order = list(legend_order)
        artist_names = [name for name in self._artists if not name.startswith('_')]
        legend_targets = self.legend_order or [*self.LEGEND_ORDER, *artist_names]
        self.draw_legend(ax, domains=legend_domains, targets=legend_targets)

        return ax

