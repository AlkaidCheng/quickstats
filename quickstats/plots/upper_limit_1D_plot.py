from typing import Optional, Union, Any

import numpy as np
import pandas as pd

from quickstats import mappings as mp
from quickstats.core.typing import Real
from .abstract_plot import AbstractPlot
from .core import DataFormat, as_dataframe
from .limit_schema import DEFAULT_LIMIT_COLUMN_MAP
from .template import (
    create_transform,
)
from .artists import (
    ErrorBand
)
from .colors import (
    ColorType
)

class UpperLimit1DPlot(AbstractPlot):
    r"""
    Plot a summary of upper limits, one row per entry — in the typical
    use case, the 95% CL limits of several analysis channels or mass
    points, compared side by side.

    A row draws whichever limit objects the `columns` draw option
    selects, each as a marker line for a point limit or a filled range
    for a band; by default the expected limit sits inside its one- and
    two-sigma bands with the observed limit over them. Selected point
    limits are also printed as text columns on the right under a header
    row (`value_columns`), and a vertical reference limit — the SM
    prediction, say — can be added with :meth:`add_reference_limit`.

    Examples
    --------
    The limits of three channels, in the column layout quickstats
    writes ('0' the expected limit, '-2'/'-1'/'1'/'2' the band edges,
    'obs' the observed limit), with the channel names as rows::

        df = pd.DataFrame(
            {'obs': [1.0, 2.0, 1.5], '0': [1.1, 1.8, 1.4],
             '-1': [0.8, 1.3, 1.0], '1': [1.5, 2.5, 1.9],
             '-2': [0.6, 1.0, 0.8], '2': [2.0, 3.2, 2.4]},
            index=['bbyy', 'bbtautau', 'bbbb'])
        UpperLimit1DPlot(df).draw(
            xlabel=r'95% CL upper limit on $\sigma/\sigma_{SM}$')

    A reference limit at the SM prediction, drawn as a vertical line
    with a band and a trailing legend entry::

        plot = UpperLimit1DPlot(df)
        plot.add_reference_limit(1.2, xerrlo=1.1, xerrhi=1.3,
                                 label='SM prediction')
        plot.draw(xlabel=r'95% CL upper limit on $\sigma$ [pb]')

    Custom band colors and labels, with the expected limit's line
    style overridden on its own::

        UpperLimit1DPlot(
            df,
            color_map={'2sigma': 'orange', '1sigma': 'limegreen'},
            label_map={'observed': 'Obs. (95% CL)'},
            styles_map={'expected': {'plot': {'linestyle': ':'}}},
        ).draw(xlabel=r'95% CL upper limit on $\sigma$ [pb]')

    The constructor options are documented on :meth:`__init__`.
    """

    parse_dataset = staticmethod(as_dataframe)
    DATA_FORMAT = DataFormat.SINGLE

    STYLES = {
        'figure': {
            'figsize': (11.111, 10.333),
            'dpi': 72,
            'facecolor': "#FFFFFF"
        },
        'axis': {
            'tick_bothsides': False,
            'spine_width': 2,
            'y_axis_styles': {
                'minor_width': 0,
            }
        },
        'legend': {
            'fontsize': 22
        },
        'plot': {
            'linestyle': '-',
            'marker': 'none',
            'markersize': 10.
        },
        'hline': {
            'ls': '--',
            'lw': 1
        }
    }

    STYLES_MAP = {
        'expected': {
            'plot': {
                'linestyle': '--',
                'marker': 'none',
                'zorder': 1.1
            }
        },
        'observed': {
            'plot': {
                'linestyle': '-',
                'marker': 'o',
                'zorder': 1.1
            }
        },
        '1sigma': {
            'fill_between': {
                'alpha': 1,
                'zorder': 0.95
            }
        },
        '2sigma': {
            'fill_between': {
                'alpha': 1,
                'zorder': 0.9
            }
        },
        'header': {
            'text': {
                'fontsize': 22,
                'verticalalignment': 'center',
                'horizontalalignment': 'center'
            }
        }
    }

    COLOR_MAP = {
        '2sigma': 'hh:darkyellow',
        '1sigma': 'hh:lightturquoise',
        'expected': 'k',
        'observed': 'k',
        'hline': 'k',
    }

    LABEL_MAP = {
        '2sigma': r'Expected limit $\pm 2\sigma$',
        '1sigma': r'Expected limit $\pm 1\sigma$',
        'expected': r'Expected limit (95% CL)',
        'observed': r'Observed limit (95% CL)',
        # the value-column headers, in the 'header' domain the header text
        # styles already use
        'header.expected': 'Exp.',
        'header.observed': 'Obs.',
    }

    COLUMN_MAP = DEFAULT_LIMIT_COLUMN_MAP

    # the canonical legend order of the standard limit objects.
    # The default legend follows it, dropping any object the draw's
    # `columns` did not include and trailing any reference-limit
    # artist; a `legend_order` draw option overrides the order
    # verbatim.
    LEGEND_ORDER = ('observed', 'expected', '1sigma', '2sigma')

    CONFIG = {
        'polygon_legend_border': True
    }

    def __init__(
        self,
        data: pd.DataFrame,
        color_map: Optional[dict[str, ColorType]] = None,
        label_map: Optional[dict[str, str]] = None,
        column_map: Optional[dict[str, str]] = None,
        styles: Optional[dict[str, Any]] = None,
        config: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, dict[str, Any]]] = None,
        template: Optional[Union[dict, str]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = 'INFO'
    ):
        """
        Parameters
        ----------
        data : pandas.DataFrame
            One row per drawn target, indexed by target name, with the
            limit values read through :attr:`UpperLimit1DPlot.COLUMN_MAP`
            ('observed'/'expected' as single columns, '1sigma'/'2sigma'
            as (lower, upper) column pairs; `column_map` remaps entries).
        color_map : dict, optional
            Overrides for the standard colors, keyed by '2sigma',
            '1sigma', 'expected', 'observed' and 'hline' (the
            horizontal separator lines).
        label_map : dict, optional
            Overrides for the standard legend labels, keyed by
            '2sigma', '1sigma', 'expected' and 'observed'. A
            ``'header.<key>'`` entry sets a value column's printed
            header (``'header.observed'``, default 'Obs.'), and an
            entry keyed by a row name sets that row's y-axis tick
            label, which otherwise defaults to the row name itself.
        column_map : dict, optional
            Overrides for the data column each standard key is read
            from, keyed by the standard key. A band is given as a
            (lower, upper) pair of column names, a point as a single
            name, e.g. ``{'observed': 'obs_run2'}``. An entry left out
            keeps its default. See :attr:`UpperLimit1DPlot.COLUMN_MAP`.
        styles : dict or str, optional
            Style overrides. The limit lines take the ``'plot'`` entry,
            the bands ``'fill_between'``, the printed values and their
            headers ``'text'``, and the separator lines ``'hline'``;
            an entry naming one object wins over the base entry for it
            (``'observed.plot'``, ``'1sigma.fill_between'``). See
            :attr:`UpperLimit1DPlot.STYLES` for the defaults.
        config : dict, optional
            Plot configuration overrides. The class defaults
            ``'polygon_legend_border'`` to True, boxing every filled
            legend entry with the ``'legend_border'`` styles.
        styles_map : dict, optional
            Style overrides grouped by the object they apply to,
            e.g. ``{'observed': {'plot': {'marker': 's'}}}``; merged
            over `styles`.
        template : dict or str, optional
            Template configuration merged beneath the explicit options:
            the name of a class template (see :attr:`TEMPLATES`), the
            path to a configuration file (JSON, YAML or TOML), or a
            dict of override fragments (``styles``, ``styles_map``,
            ``color_map``, ``label_map``, ``config``).
        figure_index : int, optional
            Index of the matplotlib figure to draw on.
        verbosity : int or str, default 'INFO'
            Logging verbosity.
        """
        # merged up the MRO, as COLOR_MAP and LABEL_MAP are, so a subclass
        # renaming one column keeps the rest rather than replacing the map
        self.column_map = mp.merge_classattr(type(self), 'COLUMN_MAP', copy=True)
        self.column_map &= column_map
        self._reference_limit_artists = []
        super().__init__(
            data=data,
            color_map=color_map,
            label_map=label_map,
            styles=styles,
            config=config,
            styles_map=styles_map,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity
        )
        # a column and a row are both looked up whole in the label map, so one
        # name meaning both would resolve the column's label for the row. The
        # ledger refuses that; the columns are declared here, the rows bound
        # per draw (see resolve_targets). Neither is ever a component of a
        # dotted domain, so neither has to survive being split or matched.
        for column in self.column_map:
            self._register_name(column, 'column', atomic=False)

    def add_reference_limit(
        self,
        x: Real,
        xerrlo: Optional[Real] = None,
        xerrhi: Optional[Real] = None,
        label: Optional[str] = None,
        name: Optional[str] = None,
        plot_styles: Optional[dict[str, Any]] = None,
        fill_styles: Optional[dict[str, Any]] = None
    ) -> None:
        """Add a vertical reference-limit line spanning all rows, with an optional band.

        Parameters
        ----------
        x : Real
            The reference value (the line's x position).
        xerrlo, xerrhi : Optional[Real], default None
            Absolute x positions of the band's lower/upper edges (not
            offsets from `x`); give both or neither.
        label : Optional[str], default None
            Legend label (the entry trails the standard limit objects).
        name : Optional[str], default None
            The name the line is styled and labeled under (defaults
            to a name derived from the label).
        plot_styles : Optional[dict], default None
            Style overrides for the line (``ax.plot``).
        fill_styles : Optional[dict], default None
            Style overrides for the band (``ax.fill_between``).
        """
        for key, value in [('x', x), ('xerrlo', xerrlo), ('xerrhi', xerrhi)]:
            if (value is not None) and (not isinstance(value, Real)):
                raise ValueError(f'`{key}` must be a real number (int or float).')
        if (xerrlo is None) and (xerrhi is None):
            xerr = None
            yerrlo = None
            yerrhi = None
        elif (xerrlo is not None) and (xerrhi is not None):
            xerr = [xerrlo, xerrhi]
            yerrlo = [0., 0.]
            yerrhi = [1., 1.]
        else:
            raise ValueError("Both 'xerrlo' and 'xerrhi' must be specified together, or both left as None.")
        artist = ErrorBand(
            x = [x, x],
            y = [0., 1.],
            xerr=xerr,
            yerrlo=yerrlo,
            yerrhi=yerrhi,
            label=label,
            styles_map={
                key: value
                for key, value in (('plot', plot_styles),
                                   ('fill_between', fill_styles))
                if value is not None
            }
        )
        self._reference_limit_artists.append(self.add_artist(artist, name=name))

    def reset_artists(self) -> None:
        super().reset_artists()
        self._reference_limit_artists.clear()

    def reset_reference_limits(self) -> None:
        """Remove the reference limits, releasing the names they were
        registered under so a later draw may reuse them for a row."""
        for name in self._reference_limit_artists:
            self.remove_artist(name)
        self._reference_limit_artists.clear()

    def _update_reference_limit_data(self, n_targets: int):
        for name in self._reference_limit_artists:
            artist = self._artists[name]
            artist.y = [0., float(n_targets)]
            if artist.yerrlo is not None:
                artist.yerrlo = [0., 0.]
            if artist.yerrhi is not None:
                artist.yerrhi = [n_targets, n_targets]

    def resolve_targets(
        self,
        targets: Optional[list[str]]=None
    ) -> list[str]:
        rows = list(self.get_dataset(copy=False).index)
        targets = self._resolve_selection(targets, rows, 'row')
        # the rows come from the index and are re-derived every draw, so they
        # are bound rather than declared; a row of '125.09' is a mass point
        for target in targets:
            self._register_name(target, 'row', atomic=False, transient=True)
        return targets

    def draw(
        self,
        targets: Optional[list[str]]=None,
        columns: Optional[Union[tuple[str], list[str]]] = ('observed', 'expected', '1sigma', '2sigma'),
        value_columns: Optional[Union[tuple[str], list[str]]] = ('observed', 'expected'),
        value_width:float = 0.15,
        value_fmt:str="{value:.2f}",
        line_indices:Optional[Union[tuple[int], list[int]]]=(0,),
        xlabel:Optional[str]=None,
        xpad:Union[float, tuple[float, float]]=0.3,
        ypad:Union[float, tuple[float, float]]=0.35,
        logx:bool=False,
        legend_order:Optional[list[str]]=None,
    ):
        """Draw the per-row limit summary.

        Parameters
        ----------
        targets : Optional[list[str]], default None
            Rows to draw, by index name (default: all rows in order).
        columns : tuple or list of str, default ('observed', 'expected', '1sigma', '2sigma')
            The limit objects to draw per row: a point key draws a
            marker line, a band key a filled range. Selection only:
            the legend keeps its standard order (the observed limit,
            the expected limit, then the one- and two-sigma bands).
        value_columns : tuple or list of str, default ('observed', 'expected')
            Point-limit values printed as text columns on the right,
            with a header row.
        value_width : float, default 0.15
            Fraction of the axis width taken by each value column.
        value_fmt : str, default "{value:.2f}"
            Format template for the printed values.
        line_indices : tuple or list of int, default (0,)
            Horizontal separator positions, counted in rows from the
            top (0 separates the value headers from the topmost row).
        xlabel : Optional[str], default None
            X-axis label.
        xpad, ypad : float or (lo, hi) pair, default 0.3 / 0.35
            Axis padding fractions: a scalar pads the upper end only,
            a ``(lo, hi)`` pair pads both ends.
        logx : bool, default False
            Use a logarithmic x-axis.
        legend_order : Optional[list[str]], default None
            Legend entry names, taken verbatim; defaults to the
            observed limit, the expected limit, the one- and two-sigma
            bands, then any reference limits.
        """
        targets = self.resolve_targets(targets)
        if not targets:
            raise RuntimeError('No targets to draw')
        columns = columns or []
        value_columns = value_columns or []
        n_targets = len(targets)
        n_value_columns = len(value_columns)
        if (value_width * n_value_columns) > 1.0:
            raise RuntimeError(
                f'Total width of value columns ({value_width} * {n_value_columns} = {value_width * n_value_columns}) exceeds 1.'
            )
        text_boundaries = np.linspace(1. - (value_width * n_value_columns), 1., n_value_columns + 1)
        text_centers = (text_boundaries[:-1] + text_boundaries[1:]) / 2

        self.reset_metadata()
        ax = self.draw_frame(logx=logx)
        transform = create_transform(transform_x='axis', transform_y='data')

        df = self.get_dataset(copy=False)
        handles = {}
        for i, target in enumerate(targets):
            data = df.loc[target].to_dict()
            for column in columns:
                resolved_column = self.column_map.get(column, column)
                # point limit
                if isinstance(resolved_column, str):
                    if resolved_column not in data:
                        raise ValueError(
                            f'Column not found: {resolved_column}'
                        )
                    x = [data[resolved_column]] * 3
                    y = [i, i + 0.5, i + 1]
                    styles = self.get_target_styles(
                        'plot', target=column, default_label=column
                    )
                    styles.setdefault('markevery', [1])
                    handle = ax.plot(x, y, **styles)[0]
                # range limit
                elif isinstance(resolved_column, (list, tuple)):
                    if len(resolved_column) != 2:
                        raise ValueError(
                            'Ranged limits must be specified as a tuple/list of columns in the form'
                            f'(lower_limit, higher_limit), not {resolved_column}'
                        )
                    x = [data[resolved_column[0]], data[resolved_column[1]]]
                    styles = self.get_target_styles(
                        'fill_between', target=column, default_label=column
                    )
                    handle = ax.fill_between(x, i, i + 1, **styles)
                else:
                    raise ValueError(
                        f'Invalid format for `column_map` value: {type(resolved_column)}'
                    )
                if column not in handles:
                    handles[column] = handle

            # draw limit values
            for j, value_column in enumerate(value_columns):
                resolved_column = self.column_map.get(value_column, value_column)
                if not isinstance(resolved_column, str):
                    raise ValueError(
                        f'Value column must be a string, not {type(resolved_column)}.'
                    )
                if resolved_column not in data:
                    raise ValueError(
                        f'Column not found: {resolved_column}'
                    )
                x = text_centers[j]
                text = value_fmt.format(value=data[resolved_column])
                text_styles = self.get_target_styles('text', target='header')
                text_styles.setdefault('transform', transform)
                ax.text(x, i + 0.5, text, **text_styles)

                # draw header
                if i == 0:
                    text = (self.get_target_label(value_column, 'header')
                            or value_column)
                    ax.text(x, n_targets + 0.3, text, **text_styles)

        # draw horizontal separating lines
        for line_index in line_indices:
            hline_styles = self.get_target_styles('hline', target='hline')
            ax.axhline(n_targets - line_index, **hline_styles)

        self.update_legend_handles(handles)

        self._update_reference_limit_data(n_targets)
        self.finalize()

        self.draw_axis_components(
            ax,
            xlabel=xlabel,
            yticks=np.arange(n_targets) + 0.5,
            yticklabels=[self.get_target_label(target) or target
                         for target in targets]
        )

        self.set_axis_range(ax, xpad=xpad, ypad=ypad)

        # the default order follows the class LEGEND_ORDER (reference-limit
        # artists trail); a caller's legend_order overrides it verbatim. Leaving
        # self.legend_order empty (as reset_metadata seeded it) selects the
        # LEGEND_ORDER default in get_legend_handles_labels.
        if legend_order is not None:
            self.legend_order = list(legend_order)

        handles, labels = self.get_legend_handles_labels()
        self.draw_legend(ax, handles, labels)

        return ax
