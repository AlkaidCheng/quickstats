from typing import Any, Optional, Union

from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat, as_instance_of
from quickstats.concepts import Histogram1D
from quickstats.plots.template import centralize_axis


class BumpHunt1DPlot(AbstractPlot):
    """
    Plot a bump-hunt result: data against a reference in the main panel,
    with the bump window edges and a per-bin significance panel below.

    The main panel draws the data histogram as error bars over the reference
    histogram as a step line, with the bump window marked by a pair of
    vertical edge lines. When a significance histogram is supplied (and
    ``show_significance`` is on), a significance panel below shows the
    per-bin significance of the data-reference deviation as filled bins
    around a zero reference line, with the bump edges mirrored onto it.

    The named targets are ``data``, ``ref`` and ``bump`` in the main panel,
    and the same roles under the ``significance`` domain in the significance
    panel: ``significance.data`` (the significance of the data deviation),
    ``significance.ref`` (the zero reference line) and ``significance.bump``
    (the mirrored window edges). Colors resolve through `color_map` (keys
    ``data``, ``ref``, ``bump``, ``significance.data``,
    ``significance.ref``), labels through `label_map` (the bare
    ``significance`` entry titles the significance panel's y-axis), and
    styles through `styles` / `styles_map` with the artist-qualified keys
    ``data.errorbar``, ``ref.hist``, ``bump.line``,
    ``significance.data.hist``, ``significance.ref.line`` and
    ``significance.bump.line`` (the mirrored edges, inheriting
    ``bump.line``).

    The default legend lists the main-panel entries (``data``, ``ref``,
    ``bump``) plus any labeled registered artist drawn on the main panel;
    the significance-panel handles (``significance.data``,
    ``significance.bump``) are registered against that panel's axis, so they
    appear only in a legend drawn on it (``draw_legend(ax_significance)``).

    The histograms load through the standard dataset surface as the named
    datasets ``'data'``, ``'ref'`` and ``'significance'``:
    ``load_data({'data': ..., 'ref': ...})`` replaces them all at once,
    on the same one-shared-binning terms as the constructor.

    Parameters
    ----------
    data_hist : Histogram1D
        The observed data histogram.
    ref_hist : Histogram1D
        The reference (background estimate) histogram; must share the data
        histogram's binning.
    sig_hist : Histogram1D, optional
        The per-bin significance of the data-reference deviation, in units
        of standard deviation; must share the data histogram's binning.
    color_map : dict, optional
        Color overrides by target (``data``, ``ref``, ``bump``,
        ``significance.data``, ``significance.ref``).
    label_map : dict, optional
        Label overrides by target (``data``, ``ref``, ``bump``,
        ``significance``).
    styles : dict or str, optional
        Style overrides, including the domain-qualified keys listed above.
    styles_map : dict, optional
        Per-domain style overrides, merged over `styles`.
    config : dict, optional
        Configuration overrides (see ``CONFIG``): ``xerr`` draws horizontal
        bin-width bars on the data points; ``significance_ref`` draws
        the zero reference line in the significance panel;
        ``polygon_legend_handle`` sets the legend handle style.
    template : str or dict, optional
        A template configuration applied under the other options.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    STYLES = {
        "legend": {
            "handletextpad": 0.3
        },
        "hist": {
            'histtype': 'step',
            'linestyle': '-',
            'linewidth': 2
        },
        'errorbar': {
            "marker": 'none',
            "markersize": None,
            'linestyle': 'none',
            "linewidth": 0,
            "elinewidth": 2,
            "capsize": 0,
            "capthick": 0
        },
        'significance.data.hist': {
            'histtype': 'stepfilled',
            'linestyle': '-',
            'linewidth': 2,
            'alpha': 0.5
        },
        'bump.line': {
            'linewidth': 2,
            'linestyle': '--'
        },
        'significance.ref.line': {
            'linewidth': 1,
            'linestyle': '--'
        }
    }

    COLOR_MAP = {
        'data': 'k',
        'ref': 'hdbs:starcommandblue',
        'bump': 'hdbs:pictorialcarmine',
        'significance.data': '#3CAEA3',
        'significance.ref': 'gray'
    }

    LABEL_MAP = {
        'bump': 'Bump',
        'data': 'Data',
        'ref': 'Reference',
        'significance': 'Significance',
        'significance.data': 'Significance',
        # the zero line carries no legend label; without the explicit
        # suppression it would inherit 'Reference' through the cascade
        'significance.ref': None
    }

    LEGEND_ORDER = ('data', 'ref', 'bump')

    CONFIG = {
        'xerr': True,
        'significance_ref': True,
        'polygon_legend_handle': 'line'
    }

    # the three roles the mapping may name, each one dataset
    DATASET_NAMES = ('data', 'ref', 'significance')

    parse_dataset = staticmethod(as_instance_of(Histogram1D))
    DATA_FORMAT = DataFormat.MAPPING

    def __init__(self,
                 data_hist: Histogram1D,
                 ref_hist: Histogram1D,
                 sig_hist: Optional[Histogram1D] = None,
                 color_map: Optional[dict[str, Any]] = None,
                 label_map: Optional[Union[dict, str]] = None,
                 styles: Optional[Union[dict, str]] = None,
                 styles_map: Optional[dict[str, Any]] = None,
                 config: Optional[dict[str, Any]] = None,
                 template: Optional[Union[str, dict]] = None,
                 figure_index: Optional[int] = None,
                 verbosity: Optional[Union[int, str]] = 'INFO'):
        data = {'data': data_hist, 'ref': ref_hist}
        if sig_hist is not None:
            data['significance'] = sig_hist
        super().__init__(data=data,
                         color_map=color_map,
                         label_map=label_map,
                         styles=styles,
                         styles_map=styles_map,
                         config=config,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)

    def parse_data(self, data: Any) -> dict[str, Histogram1D]:
        """
        Read the histogram mapping, holding the required ``'data'`` and
        ``'ref'`` datasets and the optional ``'significance'``, all on one
        shared binning.

        Parameters
        ----------
        data : dict of (str, Histogram1D)
            The input histograms, keyed by role.

        Returns
        -------
        dict of (str, Histogram1D)
            The value ``self.data`` takes.

        Raises
        ------
        TypeError
            If the input is not a mapping, or a dataset is not a Histogram1D.
        ValueError
            If a required dataset is missing, a key names no role, or the
            binnings do not match.
        """
        data = super().parse_data(data)
        unknown = sorted(set(data) - set(self.DATASET_NAMES))
        if unknown:
            raise ValueError(
                f'unknown dataset name(s): {", ".join(map(repr, unknown))}; '
                f'the datasets are {list(self.DATASET_NAMES)}'
            )
        missing = [name for name in ('data', 'ref') if name not in data]
        if missing:
            raise ValueError(
                f'missing required dataset(s): {", ".join(map(repr, missing))}'
            )
        for name in ('ref', 'significance'):
            if (name in data) and (data[name].binning != data['data'].binning):
                raise ValueError(
                    f"the '{name}' histogram must share the 'data' "
                    "histogram's binning"
                )
        return data

    def _resolve_bump_edge(self, bump_edge) -> tuple[float, float]:
        """Validate the bump window as an ordered (low, high) pair."""
        try:
            low, high = (float(v) for v in bump_edge)
        except (TypeError, ValueError):
            raise ValueError(
                f'`bump_edge` must be a (low, high) pair of numbers, got {bump_edge!r}'
            ) from None
        if not low < high:
            raise ValueError(f'`bump_edge` must satisfy low < high, got ({low}, {high})')
        return low, high

    def _draw_bump_edges(self, ax, bump_edge, target: str) -> Any:
        """Draw the bump window edges on an axis and return the legend
        handle (the first edge line)."""
        # the target-resolved styles already carry the mapped color and label
        styles = self.get_target_styles('line', target)
        first_styles = dict(styles)
        # only the first edge carries the label, so a direct ax.legend() does
        # not list the window twice
        styles.pop('label', None)
        handle = ax.axvline(bump_edge[0], **first_styles)
        ax.axvline(bump_edge[1], **styles)
        return handle

    def draw(self,
             xlabel: Optional[str] = None,
             ylabel: Optional[str] = None,
             title: Optional[str] = None,
             logy: bool = False,
             xmin: Optional[float] = None,
             xmax: Optional[float] = None,
             ymin: Optional[float] = None,
             ymax: Optional[float] = None,
             ypad: Optional[float] = None,
             normalize: bool = False,
             bump_edge: Optional[tuple[float, float]] = None,
             ylim_significance: Optional[tuple[float, float]] = None,
             ypad_significance: float = 0.2,
             show_error: bool = True,
             show_significance: bool = True,
             show_bump: bool = True):
        """
        Draw the bump-hunt plot.

        Parameters
        ----------
        xlabel : str, optional
            X-axis label, drawn under the bottom panel.
        ylabel : str, optional
            Y-axis label of the main panel.
        title : str, optional
            Title, drawn above the main panel.
        logy : bool, default False
            Use a logarithmic y-axis in the main panel.
        xmin, xmax : float, optional
            X-axis range.
        ymin, ymax : float, optional
            Y-axis range of the main panel.
        ypad : float, optional
            Fraction of the main panel's y-axis to pad; ignored when `ymax`
            is set.
        normalize : bool, default False
            Normalize the data and reference histograms.
        bump_edge : (float, float), optional
            The bump window as an ordered (low, high) pair, marked by vertical
            edge lines on every panel.
        ylim_significance : (float, float), optional
            Y-axis range of the significance panel; defaults to a symmetric
            range around zero.
        ypad_significance : float, default 0.2
            Padding fraction used when centering the significance panel's
            y-axis around zero.
        show_error : bool, default True
            Draw the data error bars.
        show_significance : bool, default True
            Draw the significance panel (requires `sig_hist`).
        show_bump : bool, default True
            Draw the bump window edges (requires `bump_edge`).

        Returns
        -------
        Axes or (Axes, Axes)
            The main axis, or (main axis, significance axis) when the
            significance panel is drawn.
        """
        data_hist = self.get_dataset('data', copy=False)
        ref_hist = self.get_dataset('ref', copy=False)
        sig_hist = (self.get_dataset('significance', copy=False)
                    if 'significance' in self.dataset_names else None)
        if normalize:
            data_hist = data_hist.normalize()
            ref_hist = ref_hist.normalize()
        if bump_edge is not None:
            bump_edge = self._resolve_bump_edge(bump_edge)

        draw_significance = show_significance and (sig_hist is not None)
        if draw_significance:
            # the significance panel is signed and centered on zero, so it can
            # never be log-scaled; logy applies to the main panel only
            ax, ax_significance = self.draw_frame(frametype='ratio', logy=logy,
                                                  logy_lower=False)
        else:
            ax = self.draw_frame(frametype='single', logy=logy)
            ax_significance = None

        handles = {}
        # a target-resolved styles copy carries the mapped color and label of
        # the target; the maps resolve inside get_target_styles when the
        # styles domain and the color/label domain coincide
        styles = self.get_target_styles('hist', 'ref')
        _, _, ref_handle = ax.hist(x=ref_hist.bin_centers,
                                   bins=ref_hist.bin_edges,
                                   weights=ref_hist.bin_content,
                                   **styles)
        handles['ref'] = ref_handle

        xerr = data_hist.bin_widths / 2. if self.config['xerr'] else None
        yerr = data_hist.bin_errors if show_error else None
        styles = self.get_target_styles('errorbar', 'data')
        data_handle = ax.errorbar(x=data_hist.bin_centers,
                                  y=data_hist.bin_content,
                                  xerr=xerr,
                                  yerr=yerr,
                                  **styles)
        handles['data'] = data_handle

        if show_bump and (bump_edge is not None):
            handles['bump'] = self._draw_bump_edges(ax, bump_edge, target='bump')
        self.update_legend_handles(handles, ax=ax)

        if ax_significance is not None:
            significance_handles = {}
            styles = self.get_target_styles('hist', 'significance.data')
            _, _, sig_handle = ax_significance.hist(x=sig_hist.bin_centers,
                                                    bins=sig_hist.bin_edges,
                                                    weights=sig_hist.bin_content,
                                                    **styles)
            significance_handles['data'] = sig_handle
            if show_bump and (bump_edge is not None):
                significance_handles['bump'] = self._draw_bump_edges(
                    ax_significance, bump_edge, target='significance.bump')
            self.update_legend_handles(significance_handles,
                                       domain='significance',
                                       ax=ax_significance)

            if ylim_significance is None:
                centralize_axis(ax_significance, which="y", ref_value=0,
                                padding=ypad_significance)

            if self.config['significance_ref']:
                line_styles = self.get_target_styles('line', 'significance.ref')
                ax_significance.axhline(0, **line_styles)

            self.draw_axis_components(ax, ylabel=ylabel, title=title)
            self.draw_axis_components(
                ax_significance, xlabel=xlabel,
                ylabel=self.get_target_label('significance'),
                ylim=ylim_significance,
            )
        else:
            self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel, title=title)

        self.set_axis_range(ax, xmin=xmin, xmax=xmax,
                            ymin=ymin, ymax=ymax, ypad=ypad)

        # render any framework-registered artists (add_hline, ...) on every panel
        self.finalize()
        self.draw_legend(ax)

        if ax_significance is not None:
            return ax, ax_significance
        return ax
