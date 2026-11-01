from typing import Optional, Union

from quickstats.core.typing import is_indexable_sequence
from quickstats.plots import General1DPlot
from quickstats.plots.core import DataFormat


class TwoAxis1DPlot(General1DPlot):
    """
    Plot data as lines and/or markers against two independent y-axes
    sharing a common x-axis.

    Columns listed in `yattribs_first` are drawn against the primary
    (left) y-axis and columns in `yattribs_second` against a secondary
    (right) y-axis, keeping two quantities with different scales — in
    the typical use case a rate and an efficiency over the same
    threshold scan — readable on one plot. Each drawn column takes the
    next color of the shared cycle and appears under its column name in
    one combined legend covering both axes.

    Examples
    --------
    A rate and an efficiency over the same threshold scan::

        import pandas as pd
        from quickstats.plots import TwoAxis1DPlot

        df = pd.DataFrame({
            'threshold': [10., 20., 30., 40.],
            'rate': [980., 410., 160., 60.],
            'efficiency': [0.99, 0.93, 0.81, 0.62],
        })
        plot = TwoAxis1DPlot(df)
        ax1, ax2 = plot.draw('threshold', 'rate', 'efficiency',
                             xlabel='threshold [GeV]',
                             ylabel_first='Rate [Hz]',
                             ylabel_second='Efficiency',
                             logy_first=True)

    Two columns on the left axis, custom colors and legend labels, and
    one column's line restyled::

        plot = TwoAxis1DPlot(
            df.assign(bkg_rate=[900., 350., 120., 40.]),
            color_map={'rate': 'crimson', 'bkg_rate': 'gray'},
            label_map={'rate': 'Signal rate', 'bkg_rate': 'Background',
                       'efficiency': 'Signal efficiency'},
            styles={'efficiency.plot': {'linestyle': '--'}},
        )
        ax1, ax2 = plot.draw('threshold', ['rate', 'bkg_rate'],
                             'efficiency')

    Parameters
    ----------
    data : pandas.DataFrame
        The input data, holding the shared x values and the drawn
        quantities as columns.
    color_map : dict, optional
        Color overrides by column name; an unmapped column takes the
        next color of the cycle.
    label_map : dict, optional
        Legend-label overrides by column name; an unmapped column is
        labeled by its name.
    styles : dict or str, optional
        Style overrides. Each drawn column takes the ``plot`` entry
        (matplotlib's line and marker options) and the error
        decorations ``fill_between`` (``errorbar`` or ``bar`` under the
        other error formats); an entry can be scoped to one column
        with the qualified key ``<column>.plot``. The tick and label
        sides of the two y-axes are declared under the
        ``primary_axis`` and ``secondary_axis`` keys of
        :attr:`STYLES_MAP`.
    styles_map : dict, optional
        Style overrides for individual columns, keyed by column name
        and merged over `styles`.
    config : dict, optional
        Configuration overrides: ``error_format`` picks how errors are
        drawn (``'fill'``, ``'errorbar'`` or ``'shade'``);
        ``inherit_color`` matches the error decoration to its
        column's color; ``isolate_error_legend`` gives it its own
        legend entry; ``error_on_top`` draws it over the data.
    config_map : dict, optional
        Configuration overrides for individual columns, keyed by
        column name.
    template : str or dict, optional
        A template configuration applied under the other options.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    DATA_FORMAT = DataFormat.SINGLE

    # Which sides carry ticks and tick labels for each y-axis. The primary
    # (left) axis keeps its ticks/labels on the left; the secondary (right,
    # twinned) axis moves them to the right. Declared here so users can
    # override them through the ``styles_map`` surface.
    STYLES_MAP = {
        'primary_axis': {
            'axis': {
                'y_axis_styles': {
                    'left': True,
                    'labelleft': True,
                    'right': False,
                    'labelright': False,
                }
            }
        },
        'secondary_axis': {
            'axis': {
                'y_axis_styles': {
                    'left': False,
                    'labelleft': False,
                    'right': True,
                    'labelright': True,
                }
            }
        },
    }

    @staticmethod
    def _resolve_columns(
        argname: str,
        yattribs: Union[str, list[str]],
        errattribs: Optional[Union[str, list[str]]],
        errname: str,
    ) -> tuple[list[str], list[Optional[str]]]:
        """Normalize one axis' column and error-column arguments: a bare
        string means one column, and a bare error string applies to every
        column of the axis."""
        columns = list(yattribs) if is_indexable_sequence(yattribs) \
            else [yattribs]
        if errattribs is None or isinstance(errattribs, str):
            errors = [errattribs] * len(columns)
        else:
            errors = list(errattribs)
            if len(errors) != len(columns):
                raise ValueError(
                    f'`{errname}` must be a column name or a list with '
                    f'one entry per `{argname}` column'
                )
        return columns, errors

    def draw(
        self,
        xattrib: str,
        yattribs_first: Union[str, list[str]],
        yattribs_second: Union[str, list[str]],
        yerrloattribs_first: Optional[Union[str, list[str]]] = None,
        yerrhiattribs_first: Optional[Union[str, list[str]]] = None,
        yerrloattribs_second: Optional[Union[str, list[str]]] = None,
        yerrhiattribs_second: Optional[Union[str, list[str]]] = None,
        xlabel: Optional[str] = None,
        ylabel_first: Optional[str] = None,
        ylabel_second: Optional[str] = None,
        title: Optional[str] = None,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ymin_first: Optional[float] = None,
        ymax_first: Optional[float] = None,
        ymin_second: Optional[float] = None,
        ymax_second: Optional[float] = None,
        ypad_first: Optional[float] = 0.3,
        ypad_second: Optional[float] = 0.3,
        logx: bool = False,
        logy_first: bool = False,
        logy_second: bool = False,
        draw_stats: bool = True,
        offset_error: bool = False,
        legend_order: Optional[list[str]] = None,
    ):
        """
        Draw the two-axis plot.

        Parameters
        ----------
        xattrib : str
            Column name for the shared x values.
        yattribs_first : str or list of str
            Column(s) drawn against the primary (left) y-axis.
        yattribs_second : str or list of str
            Column(s) drawn against the secondary (right) y-axis.
        yerrloattribs_first, yerrhiattribs_first : str or list of str, optional
            Column names for the lower/upper y errors on the primary
            axis; a single name applies to every column of the axis, a
            list gives one error column per drawn column.
        yerrloattribs_second, yerrhiattribs_second : str or list of str, optional
            The same for the secondary axis.
        xlabel : str, optional
            Shared x-axis label.
        ylabel_first, ylabel_second : str, optional
            Labels for the primary and secondary y-axes.
        title : str, optional
            Title of the plot, drawn with the ``title`` styles entry.
        xmin, xmax : float, optional
            Shared x-axis limits.
        ymin_first, ymax_first : float, optional
            Primary y-axis limits.
        ymin_second, ymax_second : float, optional
            Secondary y-axis limits.
        ypad_first, ypad_second : float, default 0.3
            Y-axis padding fractions for the primary and secondary axes.
        logx : bool, default False
            Use a logarithmic x-axis.
        logy_first, logy_second : bool, default False
            Use a logarithmic scale on the primary/secondary y-axis.
        draw_stats : bool, default True
            Draw statistical annotations configured via
            ``configure_stats`` (by column name).
        offset_error : bool, default False
            Interpret the error columns as offsets from the nominal
            values; by default they are absolute (lo, hi) positions.
        legend_order : list of str, optional
            Explicit order of the legend entries, by column name. When
            None, entries appear in drawing order (primary axis first,
            then secondary).

        Returns
        -------
        tuple of matplotlib.axes.Axes
            The primary and secondary axes ``(ax1, ax2)``.

        Raises
        ------
        ValueError
            If a column is listed more than once on one axis or on both
            axes, is not a column of the data, or an error-column list
            does not match its axis' columns.
        """
        columns_first, errlos_first = self._resolve_columns(
            'yattribs_first', yattribs_first,
            yerrloattribs_first, 'yerrloattribs_first')
        _, errhis_first = self._resolve_columns(
            'yattribs_first', yattribs_first,
            yerrhiattribs_first, 'yerrhiattribs_first')
        columns_second, errlos_second = self._resolve_columns(
            'yattribs_second', yattribs_second,
            yerrloattribs_second, 'yerrloattribs_second')
        _, errhis_second = self._resolve_columns(
            'yattribs_second', yattribs_second,
            yerrhiattribs_second, 'yerrhiattribs_second')

        # each column may appear once, on one axis: a repeated column would
        # be drawn twice and collide in the legend registry mid-draw
        for argname, columns in (('yattribs_first', columns_first),
                                 ('yattribs_second', columns_second)):
            duplicated = {c for c in columns if columns.count(c) > 1}
            if duplicated:
                raise ValueError(
                    f'duplicated column(s) in `{argname}`: '
                    f'{sorted(duplicated)}'
                )
        overlap = set(columns_first) & set(columns_second)
        if overlap:
            raise ValueError(
                f'column(s) assigned to both axes: {sorted(overlap)}; a '
                'column may be drawn on either the primary or the '
                'secondary axis, not both'
            )
        unknown = [c for c in (*columns_first, *columns_second)
                   if c not in self.data.columns]
        if unknown:
            raise ValueError(
                f'unknown column(s): {sorted(set(unknown))}; the data '
                f'columns are {list(self.data.columns)}'
            )

        ax1 = self.draw_frame(logx=logx, logy=logy_first)
        ax2 = ax1.twinx()
        if logy_second:
            ax2.set_yscale('log')

        # Continue the color cycle on the secondary axis so unmapped columns
        # on both axes receive distinct colors. ax.twinx() does not inherit
        # the primary axis' property cycle, so it is set explicitly here.
        colors = self.get_colors()
        if colors:
            offset = len(columns_first) % len(colors)
            ax2.set_prop_cycle(color=list(colors[offset:]) + list(colors[:offset]))

        for ax, columns, errlos, errhis in [
            (ax1, columns_first, errlos_first, errhis_first),
            (ax2, columns_second, errlos_second, errhis_second),
        ]:
            for column, errlo, errhi in zip(columns, errlos, errhis):
                self.draw_single_dataset(
                    ax,
                    name=None,
                    key=column,
                    xattrib=xattrib,
                    yattrib=column,
                    yerrloattrib=errlo,
                    yerrhiattrib=errhi,
                    draw_stats=draw_stats,
                    offset_error=offset_error,
                )

        # Per-axis component styling: the primary axis keeps its ticks/labels
        # on the left, the secondary on the right. The overrides live in
        # STYLES_MAP and are resolved into a fresh combined-styles copy, never
        # mutating the shared styles. The x axis belongs to the primary axes,
        # so the shared x label is set there alone.
        self.draw_axis_components(
            ax1,
            xlabel=xlabel,
            ylabel=ylabel_first,
            title=title,
            combined_styles=self.get_target_styles(target='primary_axis'),
        )
        self.draw_axis_components(
            ax2,
            ylabel=ylabel_second,
            combined_styles=self.get_target_styles(target='secondary_axis'),
        )

        self.set_axis_range(ax1, xmin=xmin, xmax=xmax,
                            ymin=ymin_first, ymax=ymax_first, ypad=ypad_first)
        self.set_axis_range(ax2, xmin=xmin, xmax=xmax,
                            ymin=ymin_second, ymax=ymax_second, ypad=ypad_second)

        # render any framework-registered artists (add_hline, ...) on both axes
        self.finalize()

        if self.config['draw_legend']:
            handles, labels = self.get_legend_handles_labels(targets=legend_order)
            # the combined legend goes on the secondary axes. ax2 is a twin
            # of ax1, added to the figure after it, and matplotlib paints
            # whole axes in that order: everything on ax1 first - its legend
            # included - then everything on ax2, so a legend on ax1 ends up
            # under ax2's artists. zorder cannot fix this, since it only
            # orders artists within one axes; the legend must live on the
            # axes painted last
            self.draw_legend(ax2, handles=handles, labels=labels)

        return ax1, ax2
