from typing import Optional, Union, Any, TypeVar
from collections.abc import Sequence, Callable, Iterable

import numpy as np
from numpy.typing import NDArray
from matplotlib.artist import Artist
from matplotlib.axes import Axes

from quickstats.core import mappings as mp
from quickstats.utils.string_utils import get_field_names, remove_format_spec
from quickstats.maths.histograms import HistComparisonMode
from quickstats.concepts import Histogram1D, StackedHistogram
from .abstract_plot import PlottingError
from .multi_data_plot import MultiDataPlot
from .template import resolve_artist_color
from .artists import has_color_specification
from .masked_series import MaskedSeries
from .comparison_options import DistributionComparisonOptions
from .core import PlotFormat, ErrorDisplayFormat, as_instance_of
from .colors import ColorType, ColormapType

T = TypeVar('T')
NumericArray = NDArray[np.float64]
HistogramType = TypeVar('HistogramType', Histogram1D, StackedHistogram)

def validate_arrays(y1: NumericArray, y2: NumericArray) -> None:
    """
    Check that two arrays have the same shape and matching values.

    Parameters
    ----------
    y1 : NumericArray
        First array to compare
    y2 : NumericArray
        Second array to compare

    Raises
    ------
    ValueError
        If arrays have different shapes or values don't match
    """
    if y1.shape != y2.shape:
        raise ValueError(f"Arrays have different shapes: {y1.shape} vs {y2.shape}")

    if not np.allclose(y1, y2):
        raise ValueError(
            "Histogram bin values do not match the supplied weights. Please check your inputs."
        )

class HistogramPlot(MultiDataPlot):
    """
    Plot pre-binned histograms, one per named dataset, as step
    histograms or as points with error bars, with a configurable
    error decoration and an optional comparison panel.

    Each dataset is a histogram of bin contents, edges and errors; a
    stacked histogram draws its components on top of each other with
    one color per component. Errors show as a shaded band, a filled
    band or error bars, and a comparison panel below the main plot
    shows the ratio or difference between chosen pairs of datasets —
    in the typical use case, the observed data over the simulated
    prediction.

    Examples
    --------
    A single histogram built from bin contents and edges::

        import numpy as np
        from quickstats.concepts import Histogram1D
        from quickstats.plots import HistogramPlot

        edges = np.linspace(50.0, 150.0, 26)
        mc = Histogram1D(
            bin_content=1000.0 * np.exp(-0.02 * edges[:-1]),
            bin_edges=edges)
        HistogramPlot(mc).draw(xlabel='$m_{jj}$', unit='GeV')

    Data drawn as points over a prediction, compared in a ratio
    panel::

        rng = np.random.default_rng(0)
        obs = Histogram1D(
            bin_content=rng.poisson(mc.bin_content).astype(float),
            bin_edges=edges, error_mode='poisson')
        plot = HistogramPlot(
            {'mc': mc, 'data': obs},
            label_map={'mc': 'MC prediction', 'data': 'Data'},
            config_map={'data': {'plot_format': 'errorbar',
                                 'error_format': 'errorbar'}})
        plot.draw(
            xlabel='$m_{jj}$', unit='GeV',
            comparison_options={
                'components': [{'reference': 'mc', 'target': 'data',
                                'mode': 'ratio'}],
                'ylabel': 'Data / MC'})

    Custom colors, with one dataset's points restyled on their own —
    a ``'data.errorbar'`` key styles the ``data`` points alone::

        plot = HistogramPlot(
            {'mc': mc, 'data': obs},
            color_map={'mc': 'steelblue', 'data': 'k'},
            styles={'hist': {'linewidth': 1},
                    'data.errorbar': {'markersize': 5}},
            config_map={'data': {'plot_format': 'errorbar'}})
        plot.draw(xlabel='$m_{jj}$', unit='GeV')

    Parameters
    ----------
    data : Histogram1D, StackedHistogram, or dict
        The input histograms: a single histogram, or a dictionary of
        histograms keyed by dataset name. A name may not contain ``.``
        or ``*`` or be one of the class's reserved words (``error``,
        ``masked`` or ``comparison``, the legend suffixes and the
        panel scope).
    color_map : dict, optional
        Color overrides by dataset name. An unmapped dataset takes
        the next color of `color_cycle`. The members of a stacked
        histogram are colored one by one: a ``'<name>.<member>'``
        entry (``'stk.s1'``) colors one member of that dataset, a
        bare ``'<member>'`` entry a member of that name in every
        stacked dataset, and an unmapped member takes the next color
        of the cycle.
    color_cycle : ColormapType, optional
        The color sequence for datasets without a `color_map` entry.
    label_map : dict, optional
        Legend-label overrides by dataset name. A ``'<name>.error'``
        entry labels a dataset's separate error entry (see the
        ``isolate_error_legend`` config option) and a
        ``'<name>.masked'`` entry the masked part of a masked
        histogram, which otherwise takes the ``'masked'`` template,
        ``'%(label)s (masked)'`` with the dataset label filled in.
        The members of a stacked histogram are legend entries of
        their own, labeled by their names: a ``'<name>.<member>'``
        entry (``'stk.s1'``) relabels one member of that dataset, a
        bare ``'<member>'`` entry a member of that name in every
        stacked dataset. Their separate error entries (see the
        ``isolate_error_legend`` config option) take the same forms
        with ``.error`` appended — ``'stk.s1.error'`` for one member,
        ``'s1.error'`` for a member of that name in every stacked
        dataset — and without one read ``'<name>.<member>.error'``.
        The dataset's own label fills the masked template of its
        masked part and, without a ``'<name>.error'`` entry, labels
        its combined error decoration (see the
        ``combine_stacked_error`` config option).
    styles : dict, optional
        Style overrides. Step histograms take the ``hist`` entry,
        point draws ``errorbar``, and the filled / shaded error
        decorations ``fill_between`` / ``bar``; a key scoped to one
        dataset (``'data.errorbar'``) styles that dataset alone. The
        masked part of a masked histogram drawn as points takes the
        ``masked.errorbar`` entry, or ``'data.masked.errorbar'`` for
        one dataset, layered over the dataset's own point styles;
        without one the masked bins are left out.
    styles_map : dict, optional
        Per-dataset style overrides, merged over `styles`.
    config : dict, optional
        Configuration overrides:

        - ``plot_format`` (default ``'hist'``): how a dataset draws,
          ``'hist'`` (step histogram) or ``'errorbar'`` (points with
          error bars).
        - ``error_format`` (default ``'shade'``): how its errors
          show, ``'shade'`` (a translucent block spanning each bin),
          ``'fill'`` (a filled band) or ``'errorbar'``.
        - ``comparison_mode`` (default ``'ratio'``): what the
          comparison panel shows — ``'ratio'`` for the target
          divided by the reference, ``'difference'`` for the target
          minus it, or a function of the two histograms returning
          the histogram to draw. Histograms add, subtract, scale and
          divide, so
          ``lambda target, reference: (target - reference) /
          reference`` draws a relative difference.
        - ``show_xerr`` (default False): give errorbar draws
          horizontal error bars spanning each bin width.
        - ``error_on_top`` (default True): draw the error decoration
          above its histogram instead of underneath.
        - ``inherit_color`` (default True): an error decoration with
          no color of its own takes the drawn color of its dataset,
          or of its member for a stacked histogram. A member reads
          the option from its own entry (``'<dataset>.<member>'`` or
          its bare name), else from the dataset's.
        - ``polygon_legend_handle`` (default ``'box'``): the sample
          drawn next to a step histogram's legend label — ``'box'``
          keeps the filled box, ``'line'`` draws a line matching the
          outline.
        - ``combine_stacked_error`` (default False): draw one error
          decoration covering a whole stacked histogram instead of
          one per component.
        - ``isolate_error_legend`` (default False): give each error
          decoration its own legend entry, labeled by the
          ``'<name>.error'`` entry of `label_map`, or
          ``'<name>.<member>.error'`` for a member of a stacked
          histogram.
        - ``comparison_object_id`` (default
          ``'comparison_{reference}_{target}'``): the name given to
          each comparison component; its styles, colors and labels
          resolve under that name.
        - ``default_ylabel``: the y-axis labels used when
          :meth:`draw` is given no ``ylabel``, one per normalization
          state; the ``{bin_width}``, ``{unit}`` and ``{space}``
          fields fill from the binning and the ``unit`` draw option.
    config_map : dict, optional
        Per-dataset configuration overrides, e.g.
        ``{'data': {'plot_format': 'errorbar'}}``. The
        ``'comparison'`` entry sets the defaults of the comparison
        panel, which otherwise draws as points with error bars.
    template : str or dict, optional
        A template configuration applied under the other options.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    parse_dataset = staticmethod(as_instance_of(Histogram1D))

    COLOR_CYCLE = "default"

    STYLES = {
        "hist": {
            "histtype": "step",
            "linestyle": "-",
            "linewidth": 2,
        },
        "errorbar": {
            "marker": "o",
            "markersize": 8,
            "linestyle": "none",
            "linewidth": 2,
            "elinewidth": 1,
            "capsize": 2,
            "capthick": 1,
        },
        "fill_between": {
            "alpha": 0.5,
            "color": "gray",
        },
        "bar": {
            "linewidth": 0,
            "alpha": 0.5,
            "color": "gray",
        },
    }

    # the legend suffixes of a dataset's error and masked entries and the
    # scope of the comparison panel; a dataset so named would take their
    # labels, styles and config
    RESERVED_NAMES = frozenset({'error', 'masked', 'comparison'})

    LABEL_MAP = {
        # the masked part of a dataset; %(label)s is the dataset label
        'masked': '%(label)s (masked)',
    }

    CONFIG = {
        'plot_format': 'hist',
        'error_format': 'shade',
        'comparison_mode': 'ratio',
        'show_xerr': False,
        "error_on_top": True,
        "inherit_color": True,
        "polygon_legend_handle": "box",
        "combine_stacked_error": False,
        "isolate_error_legend": False,
        'comparison_object_id': 'comparison_{reference}_{target}',
        'default_ylabel': {
            'unnormalized': 'Events / {bin_width:.2g}{space}{unit}',
            'normalized': 'Fraction of Events / {bin_width:.2g}{space}{unit}',
        }
    }

    CONFIG_MAP = {
        'comparison': {
            'plot_format': 'errorbar',
            'error_format': 'errorbar'
        }
    }

    def __init__(
        self,
        data: Union[T, dict[str, T]],
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[dict[str, Any]] = None,
        styles_map: Optional[dict[str, Union[dict[str, Any], str]]] = None,
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        template: Optional[Union[dict, str]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = 'INFO'
    ):
        self.histograms = {}
        super().__init__(
            data=data,
            color_map=color_map,
            color_cycle=color_cycle,
            label_map=label_map,
            styles=styles,
            styles_map=styles_map,
            config=config,
            config_map=config_map,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity,
        )

    def reset_metadata(self) -> None:
        super().reset_metadata()
        self.histograms = {}

    def set_plot_format(self, plot_format: str) -> None:
        """
        Set the plot format.

        Parameters
        ----------
        plot_format : str
            The plot format to use
        """
        self.config['plot_format'] = PlotFormat.parse(plot_format)

    def set_error_format(self, error_format: str) -> None:
        """
        Set the error format.

        Parameters
        ----------
        error_format : str
            The error format to use
        """
        self.config['error_format'] = ErrorDisplayFormat.parse(error_format)

    def get_histogram_data(
        self,
        name: Optional[str],
        normalize: bool = True,
        divide_bin_width: bool = False,
        remove_errors: bool = False,
        mask_condition: Optional[Union[Sequence[float], Callable]] = None,
        **kwargs,
    ) -> Histogram1D:
        """
        Return a copy of the named dataset's histogram with the requested
        normalization, error removal and masking applied; an unknown dataset
        name raises (see :meth:`get_dataset`).
        """
        histogram = self.get_dataset(name)
        if normalize:
            histogram.normalize(density=divide_bin_width, inplace=True)
        if remove_errors:
            histogram.remove_errors()
        if mask_condition is not None:
            histogram.mask(mask_condition)
        return histogram

    def get_comparison_data(
        self,
        reference: str,
        target: str,
        mode: Union[str, HistComparisonMode] = "ratio",
        **kwargs,
    ) -> Histogram1D:
        for key in [reference, target]:
            if key not in self.histograms:
                raise ValueError(f'Histogram data not set: {key}')
        reference_hist = self.histograms[reference]
        target_hist = self.histograms[target]
        if target_hist.binning != reference_hist.binning:
            raise ValueError('Reference and target histograms have different binnings')
        return target_hist.compare(reference_hist, mode=mode)

    def resolve_plot_options(
        self,
        datasets: Optional[list[str]] = None
    ) -> dict[str, Any]:
        datasets = self.resolve_datasets(datasets)
        if not datasets:
            raise RuntimeError('No datasets to draw')
        self.reset_color_index()
        plot_options = {}
        for name in datasets:
            plot_format = PlotFormat.parse(
                self.get_target_config('plot_format', name)
            )
            styles = self.get_target_styles(
                plot_format.artist, name, merge=False, default_label=name
            )
            # the dataset's own label, which fills its masked entry's template
            label = styles.get('label')
            data = self.get_dataset(name, copy=False)
            if isinstance(data, StackedHistogram):
                # the members are the drawn artists and the legend entries,
                # each colored and labeled under the dataset's domain; an
                # explicit per-member color list stands
                if not isinstance(styles.get('color'), list):
                    styles['color'] = self.get_stack_member_colors(
                        name, data.histograms)
                styles['label'] = self.get_stack_member_labels(name, data.histograms)
            else:
                styles.setdefault(
                    'color',
                    styles.get('color') or self.get_next_color()
                )

            error_format = ErrorDisplayFormat.parse(
                self.get_target_config('error_format', name)
            )
            error_styles = self.get_target_styles(error_format.artist, name, merge=False)
            isolate_error_legend = self.get_target_config('isolate_error_legend', name)
            if isolate_error_legend:
                # assigned, not defaulted: the styles resolution injected the
                # dataset's own label, which the isolated entries replace
                if isinstance(data, StackedHistogram):
                    # one entry per member, keyed under the member's domain
                    error_styles['label'] = [
                        self.get_isolated_error_label(self.label_map.join(name, member))
                        for member in data.histograms
                    ]
                else:
                    error_styles['label'] = self.get_isolated_error_label(name)
            else:
                error_styles.setdefault('label', styles.get('label'))
            plot_options[name] = {
                'plot_format': plot_format,
                'error_format': error_format,
                'styles': styles,
                'error_styles': error_styles,
                'masked_styles': self.resolve_masked_styles(plot_format, name, label=label),
            }
        return plot_options

    def get_stack_member_labels(
        self,
        target: str,
        members: Iterable[str],
    ) -> list[str]:
        """
        Resolve the legend labels of a stacked target's members.

        Parameters
        ----------
        target : str
            The name of the stacked target, the domain its members'
            legend entries are keyed under (``'<target>.<member>'``).
        members : iterable of str
            The member names, in stacking order.

        Returns
        -------
        List[str]
            One label per member: its ``'<target>.<member>'`` label, or
            its name when no entry addresses it.
        """
        return [
            self.get_target_label(member, target) or member
            for member in members
        ]

    def get_stack_member_colors(
        self,
        target: str,
        members: Iterable[str],
    ) -> list[ColorType]:
        """
        Resolve the colors of a stacked target's members.

        Parameters
        ----------
        target : str
            The name of the stacked target, the domain its members'
            colors are keyed under (``'<target>.<member>'``).
        members : iterable of str
            The member names, in stacking order.

        Returns
        -------
        List[ColorType]
            One color per member: its ``'<target>.<member>'`` color, or
            the next color of the cycle when no entry addresses it.
        """
        colors = []
        for member in members:
            color = self.get_target_color(member, target)
            colors.append(self.get_next_color() if color is None else color)
        return colors

    def get_stack_member_config(
        self,
        option: str,
        target: str,
        members: Iterable[str],
    ) -> list[Any]:
        """
        Resolve a config option for each member of a stacked target.

        Parameters
        ----------
        option : str
            The config option.
        target : str
            The name of the stacked target, the domain its members'
            entries are keyed under (``'<target>.<member>'``).
        members : iterable of str
            The member names, in stacking order.

        Returns
        -------
        List[Any]
            One value per member: from an entry addressing the member
            (``'<target>.<member>'``, a wildcard form or its bare
            name), else from the target's own entry, else the plain
            option.
        """
        values = []
        for member in members:
            scopes = self.config.matching_scopes(
                self.config.join(target, member), domain_suffix=option)
            scoped = next((scope for scope in scopes if scope != option), None)
            values.append(
                self.config[scoped] if scoped is not None
                else self.get_target_config(option, target)
            )
        return values

    def get_isolated_error_label(self, target: str) -> str:
        """
        Resolve the legend label of a target's separate error entry.

        Parameters
        ----------
        target : str
            The target name, or the ``'<dataset>.<member>'`` domain of a
            stacked dataset's member.

        Returns
        -------
        str
            The target's ``'<target>.error'`` label, or that key when no
            entry addresses it.
        """
        return (
            self.get_target_label('error', target)
            or self.label_map.join(target, 'error')
        )

    def resolve_masked_styles(
        self,
        plot_format: PlotFormat,
        target: str,
        aliases: Sequence[str] = (),
        label: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """
        Resolve the styles of the masked part of a target.

        Parameters
        ----------
        plot_format : PlotFormat
            The format the target draws in. Only an errorbar draw has a
            masked part, which takes the ``masked.errorbar`` entry; a
            histogram draw leaves its masked bins out and resolves
            nothing.
        target : str
            The target name. Its own entry
            (``'<target>.masked.errorbar'``) is merged over the base
            entry, which applies to every target.
        aliases : sequence of str, optional
            Alternative names of the target, in priority order after
            it, such as the kind a dataset is drawn as.
        label : str, optional
            The target's legend label, the ``%(label)s`` value of the
            ``'masked'`` label template; the target name by default.

        Returns
        -------
        Optional[Dict[str, Any]]
            The entries of the masked domain, labeled by the
            ``'<target>.masked'`` label, or None when the format draws
            no masked part or no entry styles it, which is then left
            out of the draw. The target's own point styles are not
            included: the draw layers the masked entries over them.
        """
        if plot_format != PlotFormat.ERRORBAR:
            return None
        artist = plot_format.artist
        masked_domain = self.styles.join(target, 'masked')
        masked_aliases = tuple(self.styles.join(alias, 'masked') for alias in aliases)
        # the masked part is styled when some entry names the masked domain;
        # the artist's bare entry belongs to the visible part
        scopes = self.styles.matching_scopes(masked_domain, aliases=masked_aliases,
                                             domain_suffix=artist)
        if all(scope == artist for scope in scopes):
            return None
        values = {'label': target if label is None else label}
        masked_styles = self.get_target_styles(artist, masked_domain, merge=False,
                                               aliases=masked_aliases, values=values)
        masked_styles['label'] = self.get_target_label('masked', target, values=values)
        return masked_styles

    def get_comparison_defaults(self) -> dict[str, Any]:
        """The defaults of the comparison panel options left unset: the
        ``comparison_mode`` config entry and the ``'comparison'``
        config_map formats."""
        return {
            'mode': self.get_target_config('comparison_mode'),
            'plot_format': self.get_target_config('plot_format', 'comparison'),
            'error_format': self.get_target_config('error_format', 'comparison'),
        }

    def get_comparison_reference_value(
        self,
        comparison_options: DistributionComparisonOptions,
    ) -> Optional[float]:
        """The reference level of a drawn comparison panel: the value its
        mode gives for the first component's reference histogram compared
        with itself (see :meth:`Histogram1D.comparison_reference_value`),
        or None when that is not one constant."""
        reference = self.histograms[comparison_options.components[0].reference]
        return reference.comparison_reference_value(comparison_options.mode)

    def draw_hist(
        self,
        ax: Axes,
        histogram: HistogramType,
        styles: Optional[dict[str, Any]] = None,
    ) -> list[Artist]:
        """
        Draw histogram on given axis.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on
        histogram : HistogramType
            Histogram data to plot
        styles : Optional[Dict[str, Any]], optional
            Additional style options, by default None

        Returns
        -------
        List[Artist]
            Handles for drawn histogram elements

        Raises
        ------
        ValueError
            If the histogram cannot be drawn or its type is unsupported
        """
        styles = mp.concat((self.styles["hist"], styles), copy=True)

        try:
            if isinstance(histogram, StackedHistogram):
                x = [h.bin_centers for h in histogram.histograms.values()]
                y = [h.bin_content for h in histogram.histograms.values()]
                styles['stacked'] = True
                n, _, patches = ax.hist(
                    x,
                    weights=y,
                    bins=histogram.bin_edges,
                    **styles,
                )
                handles = list(patches)

                y_base = 0.
                for n_i, y_i in zip(n, y):
                    validate_arrays(n_i - y_base, y_i)
                    y_base += y_i
            elif isinstance(histogram, Histogram1D):
                n, _, patches = ax.hist(
                    histogram.bin_centers,
                    weights=histogram.bin_content,
                    bins=histogram.bin_edges,
                    **styles,
                )
                handles = [patches]
                validate_arrays(n, histogram.bin_content)
            else:
                raise TypeError(f"Unsupported histogram type: {type(histogram)}")

            return handles

        except Exception as e:
            raise ValueError(f"Failed to draw histogram: {str(e)}") from e

    def draw_errorbar(
        self,
        ax: Axes,
        histogram: HistogramType,
        styles: Optional[dict[str, Any]] = None,
        masked_styles: Optional[dict[str, Any]] = None,
        with_error: bool = True,
    ) -> Union[Artist, tuple[Artist, Artist]]:
        """
        Draw error bars for histogram data.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on
        histogram : HistogramType
            Histogram data to plot
        styles : Optional[Dict[str, Any]], optional
            Additional style options, by default None
        masked_styles : Optional[Dict[str, Any]], optional
            Style options of the masked part of a masked histogram, drawn
            as a separate handle over `styles`; without them the masked
            bins are left out, by default None
        with_error : bool, optional
            Whether to display error bars, by default True

        Returns
        -------
        Union[Artist, Tuple[Artist, Artist]]
            Handle for the error bar plot; a masked histogram whose masked
            part is drawn returns (unmasked handle, masked handle)

        Raises
        ------
        RuntimeError
            If the histogram is fully masked
        ValueError
            If error bar plotting fails
        """
        styles = self.get_target_styles('errorbar', overrides=styles)
        series = MaskedSeries.from_histogram(
            histogram,
            xerr=with_error and self.config['show_xerr'],
            yerr=with_error,
        )
        try:
            if series.fully_masked:
                raise RuntimeError('Histogram is fully masked, nothing to draw')
            if not masked_styles:
                return series.draw(ax, 'errorbar', styles)
            return series.draw(ax, 'errorbar', styles, mp.concat((styles, masked_styles), copy=True))
        except RuntimeError:
            raise
        except Exception as e:
            raise ValueError(f"Failed to draw error bars: {str(e)}") from e

    def draw_filled_error(
        self,
        ax: Axes,
        histogram: HistogramType,
        styles: Optional[dict[str, Any]] = None,
    ) -> Optional[Artist]:
        """
        Draw filled error regions on plot.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on
        histogram : HistogramType
            Histogram data to plot
        styles : Optional[Dict[str, Any]], optional
            Additional style options, by default None

        Returns
        -------
        Optional[Artist]
            Handle for filled error region; None for a histogram without
            errors, which draws no band and warns

        Raises
        ------
        ValueError
            If filled error drawing fails, including when the histogram is
            fully masked
        """
        if not histogram.has_errors():
            self.stdout.warning('The histogram has no errors; no error band is drawn.')
            return None
        styles = self.get_target_styles('fill_between', overrides=styles)
        series = MaskedSeries.from_histogram(histogram)
        try:
            if series.fully_masked:
                raise RuntimeError('Histogram is fully masked, nothing to draw')
            # the band covers the visible bins, cut at the edges of the masked ones
            return series.draw(ax, 'fill_between', styles)
        except Exception as e:
            raise ValueError(f"Failed to draw filled error: {str(e)}") from e

    def draw_shaded_error(
        self,
        ax: Axes,
        histogram: HistogramType,
        styles: Optional[dict[str, Any]] = None,
    ) -> Artist:
        """
        Draw shaded error bars as bar plot.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on
        histogram : HistogramType
            Histogram data to plot
        styles : Optional[Dict[str, Any]], optional
            Additional style options, by default None

        Returns
        -------
        Artist
            Handle for drawn bars

        Raises
        ------
        ValueError
            If error bar shading fails
        """
        styles = mp.concat((self.styles["bar"], styles), copy=True)
        x = histogram.bin_centers
        y = histogram.bin_content
        yerr = histogram.bin_errors

        if yerr is None:
            yerr = (np.zeros_like(y), np.zeros_like(y))
            styles["color"] = "none"
            styles.pop("facecolor", None)
            styles.pop("edgecolor", None)

        height = yerr[0] + yerr[1]
        bottom = y - yerr[0]
        widths = histogram.bin_widths

        try:
            return ax.bar(x, height=height, bottom=bottom, width=widths, **styles)
        except Exception as e:
            raise ValueError(f"Failed to draw shaded error: {str(e)}") from e

    def draw_histogram_data(
        self,
        ax: Axes,
        histogram: HistogramType,
        plot_format: Union[PlotFormat, str] = 'hist',
        error_format: Union[ErrorDisplayFormat, str] = 'shade',
        styles: Optional[dict[str, Any]] = None,
        error_styles: Optional[dict[str, Any]] = None,
        masked_styles: Optional[dict[str, Any]] = None,
        domain: str = 'main'
    ) -> None:
        """
        Draw histogram data with specified plot and error formats.

        Parameters
        ----------
        ax : Axes
            Matplotlib axes to draw on
        histogram : HistogramType
            Histogram data to plot
        plot_format : Union[PlotFormat, str], optional
            Format for plotting histogram, by default 'hist'
        error_format : Union[ErrorDisplayFormat, str], optional
            Format for plotting error, by default 'shade'
        styles : Optional[Dict[str, Any]], optional
            Style options for plot, by default None
        error_styles : Optional[Dict[str, Any]], optional
            Style options for error representation, by default None
        masked_styles : Optional[Dict[str, Any]], optional
            Style options for the masked section of a masked histogram,
            by default None
        domain : str, optional
            Domain name for legend labels, by default 'main'

        Raises
        ------
        ValueError
            If plotting fails
        """
        styles = styles or {}
        error_styles = error_styles or {}
        if masked_styles is not None:
            masked_styles.setdefault('label', self.get_target_label(
                'masked', domain, values={'label': styles.get('label') or domain}))
        plot_format = PlotFormat.parse(plot_format)
        error_format = ErrorDisplayFormat.parse(error_format)

        plot_handles: list[Artist] = []
        masked_handles: list[Artist] = []
        error_handles: list[Artist] = []

        if plot_format == PlotFormat.HIST:
            handles = self.draw_hist(ax, histogram, styles=styles)
            plot_handles.extend(handles)

        def custom_draw(
            histogram_current: HistogramType,
            styles_current: dict[str, Any],
            error_styles_current: dict[str, Any],
            inherit_color: bool,
            masked_styles_current: Optional[dict[str, Any]] = None,
        ) -> None:
            if plot_format == PlotFormat.ERRORBAR:
                with_error = error_format == ErrorDisplayFormat.ERRORBAR
                handle = self.draw_errorbar(
                    ax,
                    histogram_current,
                    styles=styles_current,
                    masked_styles=masked_styles_current,
                    with_error=with_error,
                )
                # a length-2 result carries a separate masked handle
                if len(handle) == 2:
                    masked_handles.append(handle[1])
                    handle = handle[0]
                plot_handles.append(handle)

            # inherit colors from plot handle
            # priority: edgecolor > facecolor
            if not has_color_specification(error_styles_current, error_format.artist):
                plot_handle = plot_handles[len(error_handles)]
                color = resolve_artist_color(plot_handle)
                if isinstance(plot_handle, list) or (plot_format == PlotFormat.ERRORBAR):
                    plot_handle = plot_handle[0]

                zorder = plot_handle.get_zorder()
                if self.config['error_on_top']:
                    error_styles_current['zorder'] = zorder + 0.1
                if inherit_color:
                    error_styles_current['color'] = color

            if error_styles_current.get('color', None) is None:
                error_styles_current.pop('color', None)

            if error_format == ErrorDisplayFormat.FILL:
                handle = self.draw_filled_error(ax, histogram_current, styles=error_styles_current)
                error_handles.append(handle)
            elif error_format == ErrorDisplayFormat.SHADE:
                handle = self.draw_shaded_error(ax, histogram_current, styles=error_styles_current)
                error_handles.append(handle)
            elif (error_format == ErrorDisplayFormat.ERRORBAR) and (plot_format != PlotFormat.ERRORBAR):
                error_styles_current = mp.concat((error_styles_current, {'marker': 'none'}), copy=True)
                handle = self.draw_errorbar(
                    ax,
                    histogram_current,
                    styles=error_styles_current,
                    with_error=True
                )
                error_handles.append(handle)

        combine_stacked_error = self.config['combine_stacked_error']
        # errorbar plots draw errors per individual histogram
        if plot_format == PlotFormat.ERRORBAR:
            combine_stacked_error = False

        if (not isinstance(histogram, StackedHistogram)) or \
           (isinstance(histogram, StackedHistogram) and combine_stacked_error):
            error_color = error_styles.get('color')
            # a per-member color list cannot color the one combined artist;
            # drop it so the realized plot color is inherited at draw time
            if isinstance(error_color, list):
                error_color = None
            error_label = error_styles.get('label')
            # a stacked dataset's per-member labels do not label its one
            # combined band: it takes its own entry, else its isolated
            # entry reads its key and its shared entry the dataset's label
            if isinstance(error_label, list):
                if self.get_target_config('isolate_error_legend', domain):
                    error_label = self.get_isolated_error_label(domain)
                else:
                    error_label = (
                        self.get_target_label('error', domain)
                        or self.get_target_label(domain)
                        or domain
                    )
            error_styles = mp.concat(
                (error_styles, {'label': error_label}),
                copy=True
            )
            # an absent color stays absent (an explicit None key would read
            # as a color specification and block the inheritance)
            if error_color is None:
                error_styles.pop('color', None)
            else:
                error_styles['color'] = error_color
            if masked_styles is not None:
                masked_label = self.get_target_label(
                    'masked', domain, values={'label': styles.get('label') or domain}) or domain
                masked_styles = mp.concat(
                    (masked_styles, {'label': masked_label}),
                    copy=True
                )
            inherit_color = self.get_target_config('inherit_color', domain)
            custom_draw(histogram, styles, error_styles, inherit_color, masked_styles)
        elif isinstance(histogram, StackedHistogram):
            def make_list(option: Any) -> list[Any]:
                if option is None:
                    return [None] * histogram.count
                if not isinstance(option, list):
                    return [option] * histogram.count
                if len(option) != histogram.count:
                    raise ValueError(
                        f"Option list length ({len(option)}) does not match histogram count ({histogram.count})"
                    )
                return option

            colors = make_list(styles.get('color', None))
            labels = make_list(styles.get('label', None))
            error_colors = make_list(error_styles.get('color', None))
            error_labels = make_list(error_styles.get('label', None))
            if masked_styles is not None:
                masked_labels = make_list(masked_styles.get('label', None))
            else:
                masked_labels = [None] * histogram.count
            inherit_colors = self.get_stack_member_config(
                'inherit_color', domain, histogram.histograms.keys())

            for i, (_, histogram_i) in enumerate(histogram.offset_histograms()):
                styles_i = mp.concat(
                    (styles, {'color': colors[i], 'label': labels[i]}),
                    copy=True
                )
                error_styles_i = mp.concat(
                    (error_styles, {'label': error_labels[i]}),
                    copy=True
                )
                # an absent color stays absent, so the member's error
                # decoration inherits the member's drawn color
                if error_colors[i] is None:
                    error_styles_i.pop('color', None)
                else:
                    error_styles_i['color'] = error_colors[i]
                if masked_styles is not None:
                    masked_styles_i = mp.concat(
                        (masked_styles, {'label': masked_labels[i]}),
                        copy=True
                    )
                else:
                    masked_styles_i = None
                custom_draw(histogram_i, styles_i, error_styles_i, inherit_colors[i],
                            masked_styles_i)

        handles = {}
        # there should be one-to-one correspondence between plot handle and error handle
        # except when plotting stacked histograms but showing merged errors
        if isinstance(histogram, StackedHistogram) and combine_stacked_error:
            if len(plot_handles) != histogram.count or (len(error_handles) != 1 and histogram.has_errors()):
                raise ValueError(
                    f"Mismatch in handle counts. Expected {histogram.count} plot handles "
                    f"and 1 error handle, got {len(plot_handles)} and {len(error_handles)}"
                )
            # reverse legend order for stacked histogram
            keys = list(histogram.histograms.keys())[::-1]
            plot_handles = plot_handles[::-1]
            for name, handle in zip(keys, plot_handles):
                handles[self.legend_data.format(domain, name)] = handle
            if histogram.has_errors():
                handles[self.legend_data.format(domain, 'error')] = error_handles[0]
        else:
            if plot_format == PlotFormat.ERRORBAR and error_format == ErrorDisplayFormat.ERRORBAR:
                error_handles = [None] * len(plot_handles)
            elif len(plot_handles) != len(error_handles):
                raise ValueError(
                    f"Mismatch in handle counts: {len(plot_handles)} plot handles "
                    f"vs {len(error_handles)} error handles"
                )

            if isinstance(histogram, StackedHistogram):
                # reverse legend order for stacked histogram
                keys = [self.legend_data.format(domain, name)
                        for name in histogram.histograms.keys()][::-1]
            else:
                keys = [domain]
            plot_handles = plot_handles[::-1]
            error_handles = error_handles[::-1]
            isolate_error_legend = self.config['isolate_error_legend']
            for key, plot_handle, error_handle in zip(keys, plot_handles, error_handles):
                # hist plots with histtype 'step' or 'stepfilled' yield a list
                if isinstance(plot_handle, list):
                    plot_handle = plot_handle[0]

                if error_handle is None:
                    handles[key] = plot_handle
                else:
                    if isolate_error_legend:
                        handles[key] = plot_handle
                        handles[self.legend_data.format(key, 'error')] = error_handle
                    else:
                        handles[key] = (
                            (plot_handle, error_handle)
                            if self.config['error_on_top']
                            else (error_handle, plot_handle)
                        )

        if len(masked_handles) > 0:
            handles[self.legend_data.format(domain, 'masked')] = masked_handles[0]

        self.histograms[domain] = histogram
        self.update_legend_handles(handles)

    def get_drawn_plot_color(self, domain: str) -> Optional[ColorType]:
        """
        Get the visible color of the plot artist drawn for a domain.

        Parameters
        ----------
        domain : str
            The domain the artist was registered under (a dataset name, or
            a comparison object id).

        Returns
        -------
        Optional[ColorType]
            The drawn color, or None when the domain holds no single
            plot artist (not drawn, or the per-member entries of a stacked
            histogram).
        """
        entry = self.legend_data.get(domain)
        handle = getattr(entry, 'handle', None)
        if isinstance(handle, tuple):
            # a (plot, error) pair, drawn in the order error_on_top gives
            handle = handle[0] if self.config['error_on_top'] else handle[1]
        return resolve_artist_color(handle)

    def draw_comparison_data(
        self,
        ax: Axes,
        reference : str,
        target: str,
        mode: Union[HistComparisonMode, str] = 'ratio',
        plot_format: Union[PlotFormat, str] = 'hist',
        error_format: Union[ErrorDisplayFormat, str] = 'shade',
        styles: Optional[dict[str, Any]] = None,
        error_styles: Optional[dict[str, Any]] = None,
        show_error: Optional[bool] = None,
        **kwargs
    ) -> None:
        """
        Draw comparison data on the plot.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axis on which to draw the comparison data.
        reference : str
            The reference histogram key.
        target : str
            The target histogram key.
        mode : Union[HistComparisonMode, str], optional
            Comparison mode, by default "ratio".
        plot_format : Union[PlotFormat, str], optional
            Format for plotting the comparison data, by default 'hist'.
        error_format : Union[ErrorDisplayFormat, str], optional
            Format for plotting the error, by default 'shade'.
        styles : Dict, optional
            Styling options for the plot, by default None.
        error_styles : Dict, optional
            Styling options for the error representation, by default None.
        show_error : bool, optional
            False draws the comparison without its errors; None (the
            default) and True draw them.

        Raises
        ------
        ValueError
            If the histogram data for the reference or target is not set.
        """

        histogram = self.get_comparison_data(
            reference=reference,
            target=target,
            mode=mode
        )
        if show_error is False:
            histogram.remove_errors()

        domain = self.config['comparison_object_id'].format(reference=reference,
                                                            target=target)
        self.histograms[domain] = histogram

        # the comparison inherits the color of its target's drawn plot
        # artist; an explicit component color takes priority
        if (
            not has_color_specification(styles or {}, PlotFormat.parse(plot_format).artist)
            and self.get_target_config('inherit_color', domain)
        ):
            color = self.get_drawn_plot_color(target)
            if color is not None:
                styles = mp.concat((styles or {}, {'color': color}), copy=True)

        self.draw_histogram_data(
            ax=ax,
            histogram=histogram,
            plot_format=plot_format,
            error_format=error_format,
            styles=styles,
            error_styles=error_styles,
            domain=domain,
        )

        if histogram.has_errors():
            ylim = (
                np.nanmin(histogram.rel_bin_errlo),
                np.nanmax(histogram.rel_bin_errhi)
            )
        else:
            y = histogram.bin_content
            ylim = (np.nanmin(y), np.nanmax(y))
        if not (np.isnan(ylim[0]) or np.isnan(ylim[1])):
            self.stretch_axis(ax, ylim=ylim)

    def resolve_xlabel(
        self,
        xlabel: Optional[str] = None,
        unit: Optional[str] = None
    ):
        if (xlabel is None) or (unit is None):
            return xlabel
        return f'{xlabel} [{unit}]'

    def resolve_ylabel(
        self,
        ylabel: Optional[str] = None,
        unit: Optional[str] = None,
        normalize: bool = False,
        divide_bin_width: bool = False,
        reference: Optional[str] = None,
    ) -> str:
        """
        Resolve the y-axis label from the label template and the histogram
        binning.

        Parameters
        ----------
        ylabel : str, optional
            Custom y-axis label that takes precedence if provided
        unit : str, optional
            Unit of measurement
        normalize : bool, default False
            Whether the histogram is normalized
        divide_bin_width : bool, default False
            Whether the histogram is divided by bin width, in which case
            the label carries the unit in place of a bin width
        reference : str, optional
            Name of the reference histogram to take the binning from

        Returns
        -------
        Optional[str]
            Formatted y-axis label, or None if the plotted histograms have
            different binnings and no reference is given

        Raises
        ------
        ValueError
            If histograms are not initialized when the bin width is needed
        PlottingError
            If the reference histogram cannot be accessed
        """
        ylabel = ylabel or self.config['default_ylabel'].get(
            'normalized' if normalize else 'unnormalized', ''
        )
        field_names = get_field_names(ylabel)
        if (not field_names) or (('unit' not in field_names) and ('bin_width' not in field_names)):
            return ylabel
        unit = unit or ''
        if 'bin_width' not in field_names:
            return ylabel.format(unit=unit)
        space = ' ' if unit else ''
        if divide_bin_width:
            # the contents are per unit of the observable, so the label carries
            # the unit alone and no bin width to format
            return remove_format_spec(ylabel, 'bin_width').format(
                unit=unit, bin_width='' if unit else '1', space=''
            )

        if not self.histograms:
            raise ValueError('Failed to deduce bin width for ylabel: histograms not initialized')

        try:
            histograms = (
                [self.histograms[reference]]
                if reference
                else list(self.histograms.values())
            )
        except Exception as e:
            raise PlottingError(f"Failed to get reference histogram: {str(e)}") from e

        if not all(h.uniform_binning for h in histograms):
            return remove_format_spec(ylabel, 'bin_width').format(
                unit=unit, bin_width='Bin Width', space=space
            )

        first_hist = histograms[0]
        if all(first_hist.binning == h.binning for h in histograms[1:]):
            return ylabel.format(unit=unit, bin_width=first_hist.bin_widths[0], space=space)

        self.stdout.warning(
            'Attempting to deduce bin width for ylabel but the '
            'plotted histograms have different binnings. Please '
            'use the "primary_target" option to set the target '
            'histogram used for binning inference.'
        )
        return None

    def draw(
        self,
        datasets: Optional[list[str]] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        title: Optional[str] = None,
        unit: Optional[str] = None,
        divide_bin_width: bool = False,
        normalize: bool = False,
        show_error: bool = True,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        ypad: float = 0.3,
        logx: bool = False,
        logy: bool = False,
        mask_condition: Optional[Union[Sequence[float], Callable]] = None,
        comparison_options: Optional[Union[DistributionComparisonOptions, dict[str, Any], list[dict[str, Any]]]] = None,
        legend_order: Optional[list[str]] = None,
        primary_target: Optional[str] = None,
    ) -> Union[Axes, tuple[Axes, Axes]]:
        """
        Draw the selected datasets as histograms, with an optional comparison
        (ratio/difference) panel.

        Parameters
        ----------
        datasets : Optional[List[str]], default None
            The datasets to draw, by name; ``None`` draws every loaded
            dataset in data order.
        xlabel, ylabel : Optional[str], default None
            Axis labels; the y-label defaults to the configured
            ``default_ylabel`` template.
        title : Optional[str], default None
            Title of the plot, drawn with the ``title`` styles entry.
        unit : Optional[str], default None
            The unit of the observable, appended to the axis labels.
        divide_bin_width : bool, default False
            Divide the bin contents by the bin width.
        normalize : bool, default False
            Normalize each histogram to unit area.
        show_error : bool, default True
            Draw the error decoration of each dataset.
        xmin, xmax, ymin, ymax : Optional[float], default None
            Axis range of the main panel.
        ypad : float, default 0.3
            Upper y-padding fraction of the main panel.
        logx, logy : bool, default False
            Use a logarithmic x/y-axis.
        mask_condition : sequence of float or callable, optional
            A ``[min, max]`` range or a ``f(x, y)`` predicate masking the
            matching bins of every dataset, the members of a stacked
            histogram alike. With an ``errorbar`` plot format the masked
            bins draw separately in the ``masked.errorbar`` styles, or
            are left out without such an entry; with a histogram format
            they are simply not drawn (as bins of zero content), and no
            masked styles apply.
        comparison_options : DistributionComparisonOptions, dict or list of dict, default None
            The comparison panel, a :class:`~quickstats.plots.DistributionComparisonOptions`
            or a dict with its keys::

                {'components': [{'reference': 'mc', 'target': 'data'}],
                 'ylabel': 'Data / MC'}

            Each component names the datasets compared, with optional
            ``mode``, formats, styles and ``show_error``; top-level keys
            set component defaults and decorate the panel. The panel's
            reference line and default label follow its ``mode``: the
            top-level one, else the mode every component sets when they
            agree, else the ``comparison_mode`` config default; a callable
            mode puts the line at the value it gives for the reference
            compared with itself, when that is a constant, and sets no
            default label. The options and their defaults are those of
            :class:`~quickstats.plots.DistributionComparisonOptions` and
            :class:`~quickstats.plots.DistributionComparisonComponent`; an unknown
            key is refused. The panel is documented with examples in
            :doc:`/plotting/comparison-options`.
        legend_order : Optional[List[str]], default None
            Legend entry names, taken verbatim; defaults to every labeled
            entry.
        primary_target : Optional[str], default None
            The dataset whose binning resolves the ``default_ylabel``
            bin-width field; defaults to the first drawn.

        Returns
        -------
        Union[Axes, Tuple[Axes, Axes]]
            The main axes, or the (main, comparison) axes when a
            comparison panel is drawn.
        """
        plot_options = self.resolve_plot_options(datasets)
        if comparison_options is not None:
            comparison_options = DistributionComparisonOptions.parse(
                comparison_options, defaults=self.get_comparison_defaults())

        if comparison_options is not None:
            ax, ax_ratio = self.draw_frame(frametype='ratio', logx=logx, logy=logy)
        else:
            ax = self.draw_frame(frametype='single', logx=logx, logy=logy)
            ax_ratio = None

        hist_options = {
            'normalize': normalize,
            'divide_bin_width': divide_bin_width,
            'remove_errors': not show_error,
            'mask_condition': mask_condition
        }
        for name, options in plot_options.items():
            histogram = self.get_histogram_data(
                name=name,
                **hist_options
            )
            self.draw_histogram_data(
                ax,
                histogram=histogram,
                domain=name,
                **options
            )

        xlabel = self.resolve_xlabel(
            xlabel=xlabel,
            unit=unit
        )
        ylabel = self.resolve_ylabel(
            ylabel=ylabel,
            unit=unit,
            normalize=normalize,
            divide_bin_width=divide_bin_width,
            reference=primary_target
        )
        self.finalize()
        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel, title=title)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, ypad=ypad)

        if self.config['draw_legend']:
            if legend_order is None:
                legend_order = self.get_labeled_legend_domains()
            self.draw_legend(ax, targets=legend_order)

        if comparison_options is not None:
            for name in comparison_options.datasets:
                if name not in self.histograms:
                    self.histograms[name] = self.get_histogram_data(
                        name=name,
                        **hist_options
                    )
            for component in comparison_options.components:
                self.draw_comparison_data(
                    ax_ratio,
                    reference=component.reference,
                    target=component.target,
                    mode=comparison_options.resolve(component, 'mode'),
                    plot_format=comparison_options.resolve(component, 'plot_format'),
                    error_format=comparison_options.resolve(component, 'error_format'),
                    styles=component.styles,
                    error_styles=component.error_styles,
                    show_error=component.show_error,
                )
            self.decorate_comparison_axis(
                ax, ax_ratio, mode=comparison_options.mode, ylabel=comparison_options.ylabel,
                ylim=comparison_options.ylim, ypad=comparison_options.ypad,
                reference_value=self.get_comparison_reference_value(comparison_options))
            return ax, ax_ratio

        return ax
