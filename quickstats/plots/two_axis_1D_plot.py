from typing import Optional

from quickstats.plots import General1DPlot


class TwoAxis1DPlot(General1DPlot):
    """
    Plot 1D data against two independent y-axes sharing a common x-axis.

    Datasets listed in ``datasets_first`` are drawn against the primary
    (left) y-axis and datasets in ``datasets_second`` against a secondary
    (right) y-axis created with ``ax.twinx()``. Both axes cycle the same
    colormap so every dataset receives a distinct color, and a single
    combined legend is drawn covering both axes.

    Notes
    -----
    Styling follows the standard domain surface. ``label_map`` maps a
    dataset name to its legend label and ``styles_map`` / ``color_map`` map
    a dataset name to per-dataset style / color overrides, exactly as in
    :class:`General1DPlot`. The tick/label sides of the two y-axes are declared
    in :attr:`STYLES_MAP` under the ``'primary_axis'`` and ``'secondary_axis'``
    domains and can be customized through the ``styles_map`` constructor
    option.
    """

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

    def draw(
        self,
        xattrib: str,
        yattrib: str,
        datasets_first: list[str],
        datasets_second: list[str],
        yerrloattrib: Optional[str] = None,
        yerrhiattrib: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel_first: Optional[str] = None,
        ylabel_second: Optional[str] = None,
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
        legend_order: Optional[list[str]] = None,
    ):
        """
        Draw the two-axis plot.

        Parameters
        ----------
        xattrib : str
            Column name for the shared x values.
        yattrib : str
            Column name for the y values.
        datasets_first : list of str
            Datasets drawn against the primary (left) y-axis, by name;
            single-frame data's one un-named dataset is addressed with a
            literal ``None`` entry.
        datasets_second : list of str
            Datasets drawn against the secondary (right) y-axis, by name.
        yerrloattrib, yerrhiattrib : str, optional
            Column names for the lower/upper y errors.
        xlabel : str, optional
            Shared x-axis label.
        ylabel_first, ylabel_second : str, optional
            Labels for the primary and secondary y-axes.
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
            Draw statistical annotations configured via ``configure_stats``.
        legend_order : list of str, optional
            Explicit order of legend entries. When None, entries appear in the
            order the datasets are drawn (primary axis first, then secondary).

        Returns
        -------
        tuple of matplotlib.axes.Axes
            The primary and secondary axes ``(ax1, ax2)``.

        Raises
        ------
        ValueError
            If a dataset is listed more than once on one axis, on both
            axes, or is not a dataset of the data.
        """
        # each dataset may appear once, on one axis: a repeated dataset would
        # be drawn twice and collide in the legend registry mid-draw
        for argname, datasets in (('datasets_first', datasets_first),
                                  ('datasets_second', datasets_second)):
            duplicated = {d for d in datasets if datasets.count(d) > 1}
            if duplicated:
                raise ValueError(
                    f'duplicated dataset(s) in `{argname}`: '
                    f'{sorted(duplicated, key=repr)}'
                )
        overlap = set(datasets_first) & set(datasets_second)
        if overlap:
            raise ValueError(
                'dataset(s) assigned to both axes: '
                f'{sorted(overlap, key=repr)}; a dataset may be drawn on '
                'either the primary or the secondary axis, not both'
            )
        # for dict-form data, reject unknown names up front rather than
        # surfacing them from data access mid-draw
        if not self.is_single_data():
            requested = [*datasets_first, *datasets_second]
            if requested:
                self.resolve_datasets(requested)

        self.reset_metadata()

        ax1 = self.draw_frame(logx=logx, logy=logy_first)
        ax2 = ax1.twinx()
        if logy_second:
            ax2.set_yscale('log')

        # Continue the color cycle on the secondary axis so unmapped datasets
        # on both axes receive distinct colors. ax.twinx() does not inherit
        # the primary axis' property cycle, so it is set explicitly here.
        colors = self.get_colors()
        if colors:
            offset = len(datasets_first) % len(colors)
            ax2.set_prop_cycle(color=list(colors[offset:]) + list(colors[:offset]))

        for ax, datasets in [(ax1, datasets_first), (ax2, datasets_second)]:
            for name in datasets:
                self.draw_single_dataset(
                    ax,
                    name=name,
                    xattrib=xattrib,
                    yattrib=yattrib,
                    yerrloattrib=yerrloattrib,
                    yerrhiattrib=yerrhiattrib,
                    draw_stats=draw_stats,
                )

        # Per-axis component styling: the primary axis keeps its ticks/labels
        # on the left, the secondary on the right. The overrides live in
        # STYLES_MAP and are resolved into a fresh combined-styles copy, never
        # mutating the shared styles.
        self.draw_axis_components(
            ax1,
            xlabel=xlabel,
            ylabel=ylabel_first,
            combined_styles=self.get_target_styles(target='primary_axis'),
        )
        self.draw_axis_components(
            ax2,
            xlabel=xlabel,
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
            # under ax2's curves. zorder cannot fix this, since it only
            # orders artists within one axes; the legend must live on the
            # axes painted last
            self.draw_legend(ax2, handles=handles, labels=labels)

        return ax1, ax2
