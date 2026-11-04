from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

from quickstats.maths.numerics import to_string
from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat, as_dataframe, get_cmap_rgba
from quickstats.plots.colors import ColormapType, ColorType


class StackedBarChart(AbstractPlot):
    """
    Plot the category composition of each sample as a stacked horizontal
    percentage bar.

    Each row of the input dataframe is a sample (one horizontal bar) and
    each column a category (one colored section per bar); every row is
    normalized to 100%. Each section's percentage can be printed on it, in
    a text color chosen for contrast against the section color.

    Examples
    --------
    The category composition of three samples — in the typical use
    case, how each production mode populates the analysis categories::

        df = pd.DataFrame(
            {'0-jet': [62.0, 10.0, 4.0],
             '1-jet': [30.0, 42.0, 16.0],
             '2-jet': [8.0, 48.0, 80.0]},
            index=['ggF', 'VBF', 'ttH'])
        StackedBarChart(df).draw()

    A custom category color and legend label, a renamed sample, and one
    category hatched on its own::

        StackedBarChart(
            df,
            color_map={'2-jet': 'steelblue'},
            label_map={'category.2-jet': '2 or more jets',
                       'sample.ggF': 'ggF (Run 2)'},
            styles={'category.2-jet.barh': {'hatch': '//'}},
        ).draw(xlabel='Category composition [%]')

    Parameters
    ----------
    data : pandas.DataFrame
        The input data: one row per sample, one column per category, with
        non-negative entries; each row is normalized to percentages when
        drawn. Sample and category names must be strings without ``'.'``
        or ``'*'`` and free of duplicates (a non-string index or column
        set, e.g. the default integer index, is coerced to strings; the
        names ``'text_on_dark'`` / ``'text_on_light'`` are reserved).
    color_map : dict, optional
        Color overrides: per category (``'<category>'`` /
        ``'category.<category>'``) and the two colors of the printed
        percentages (``'text_on_dark'`` / ``'text_on_light'``), chosen
        per bar section for contrast against the section color (see
        :meth:`get_text_color`). A category without an entry takes the
        next color of `color_cycle` in column order.
    color_cycle : list, str or ListedColormap, default "simple_contrast"
        The color cycle supplying the per-category fallback colors; it is
        resampled when it holds fewer colors than there are categories.
    label_map : dict, optional
        Label overrides: ``'category.<category>'`` for the legend entries
        and ``'sample.<sample>'`` for the y tick labels (both falling back
        to the bare ``'<name>'`` key, then to the name itself).
    styles : dict or str, optional
        Style overrides. The bars take the ``barh`` entry, scoped to a
        single category as ``'category.<category>.barh'``; the printed
        percentages take ``value_text`` (an explicit ``color`` there
        overrides the contrast pair of `color_map`).
    styles_map : dict, optional
        Per-category style overrides (``'category.<category>'`` keys),
        merged over `styles`.
    config : dict, optional
        Configuration overrides (see ``CONFIG``): ``fig_bar_width`` and
        ``fig_bar_height`` size the figure under the default ``'auto'``
        figure figsize; ``value_text_anchor`` places each printed
        percentage within its bar section as fractional (x, y)
        coordinates; ``text_color_threshold`` is the darkness threshold
        of :meth:`get_text_color`.
    template : str or dict, optional
        A template configuration applied under the other options.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    DATA_FORMAT = DataFormat.SINGLE

    STYLES = {
        'figure':{
            # 'auto' fits the number of drawn samples via the
            # fig_bar_width / fig_bar_height config options
            'figsize': 'auto',
            'dpi': 200
        },
        'axis': {
            'major_length': 8,
            'minor_length': 0,
            'major_width': 1,
            'minor_width': 0,
            'labelsize': 12,
            'tick_bothsides': False,
            'direction': 'out'
        },
        'xlabel': {
            'fontsize': 12,
            'loc' : 'right',
            'labelpad': 3
        },
        'ylabel': {
            'fontsize': 12,
            'loc' : 'top',
            'labelpad': 10
        },
        'barh':{
            'height': 0.8
        },
        # in-bar percentage labels; deliberately not 'text', which the
        # framework reserves for the analysis-label text options
        'value_text':{
            'fontsize': 10,
            'horizontalalignment': 'center',
            'verticalalignment': 'center'
        },
        'legend':{
            'ncol': 'auto',
            'bbox_to_anchor': (0, 1),
            'loc': 'lower left',
            'fontsize': 10
        }
    }

    COLOR_MAP = {
        # the percentage-text contrast pair, chosen per bar section against
        # the section color (see get_text_color)
        'text_on_dark': 'white',
        'text_on_light': 'darkgray'
    }

    CONFIG = {
        'fig_bar_width': 12,
        'fig_bar_height': 0.5,
        # fractional (x, y) position of a value text within its bar
        # section: x across the section width, y across the bar height
        'value_text_anchor': (0.5, 0.5),
        # the r*g*b product below which a section counts as dark
        'text_color_threshold': 0.5
    }

    # the color_map keys of the text contrast pair; a sample or category
    # under either name would capture the pair's colors through the bare-key
    # fallback, so the names are refused
    RESERVED_NAMES = frozenset({'text_on_dark', 'text_on_light'})

    def __init__(
        self,
        data: pd.DataFrame,
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = "simple_contrast",
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[Union[dict, str]] = None,
        styles_map: Optional[dict[str, Any]] = None,
        config: Optional[dict[str, Any]] = None,
        template: Optional[Union[str, dict]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = 'INFO',
    ):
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


    @staticmethod
    def parse_dataset(data: pd.DataFrame) -> pd.DataFrame:
        """
        Read the composition matrix, copied and with string names.

        Parameters
        ----------
        data : pandas.DataFrame
            The composition matrix: samples as the index, categories as the
            columns. The data is copied; non-string sample or category
            names are coerced to strings.

        Returns
        -------
        pandas.DataFrame
            The copied frame, with string sample and category names.

        Raises
        ------
        TypeError
            If the input is not a DataFrame.
        ValueError
            If the frame is empty or carries duplicated sample or
            category names.
        """
        data = as_dataframe(data)
        if data.empty:
            raise ValueError('`data` must contain at least one sample and one category')
        # sample and category names feed the dotted-domain grammar, so a
        # non-string index or column set (e.g. the default integer index) is
        # coerced to str on a copy; the duplicate checks run afterwards so a
        # collision the coercion creates (e.g. 1 and '1') is still caught
        data = data.copy()
        if any(not isinstance(name, str) for name in data.index):
            data.rename(index=str, inplace=True)
        if any(not isinstance(name, str) for name in data.columns):
            data.rename(columns=str, inplace=True)
        for axis, kind in ((data.index, 'sample'), (data.columns, 'category')):
            if axis.has_duplicates:
                duplicated = sorted(axis[axis.duplicated()])
                raise ValueError(f'duplicated {kind} name(s): {duplicated}')
        return data

    def get_text_color(self, r: float, g: float, b: float) -> ColorType:
        """
        Choose the percentage-text color contrasting with a bar section color.

        A section whose ``r * g * b`` product falls below the
        ``text_color_threshold`` config value counts as dark and takes the
        ``text_on_dark`` color from `color_map`; any other section takes
        ``text_on_light``.

        Parameters
        ----------
        r, g, b : float
            The RGB components of the section color, in [0, 1].

        Returns
        -------
        ColorType
            The resolved text color.
        """
        if r * g * b < self.config['text_color_threshold']:
            return self.get_target_color('text_on_dark')
        return self.get_target_color('text_on_light')

    def _resolve_names(
        self,
        requested: Optional[list],
        known: pd.Index,
        kind: str,
    ) -> list[str]:
        """Resolve a draw-time sample/category selection against the data,
        coercing non-string entries like the constructor coerces the frame."""
        if requested is not None:
            requested = [
                name if isinstance(name, str) else str(name)
                for name in requested
            ]
        resolved = self._resolve_selection(requested, list(known), kind)
        if not resolved:
            raise ValueError(f'no {kind} selected')
        return resolved

    def _resolve_figure_options(self, n_samples: int) -> dict:
        """Resolve the figure styles, computing an ``'auto'`` figsize from
        the number of drawn samples (``fig_bar_width`` x
        ``fig_bar_height`` per sample)."""
        figure_options = self.get_target_styles('figure')
        figsize = figure_options.get('figsize')
        if isinstance(figsize, str):
            if figsize != 'auto':
                raise ValueError(
                    f"figure figsize must be a (width, height) pair or "
                    f"'auto', got {figsize!r}"
                )
            figure_options['figsize'] = (
                self.config['fig_bar_width'],
                self.config['fig_bar_height'] * n_samples,
            )
        return figure_options

    def _resolve_composition(self, samples: list[str],
                             categories: list[str]) -> tuple:
        """Select the requested rows and columns and normalize each row to
        percentages.

        Returns
        -------
        (numpy.ndarray, numpy.ndarray)
            The section widths and their cumulative sums, one row per
            sample and one column per category.

        Raises
        ------
        ValueError
            If a selected row cannot be normalized (zero row sum or
            non-finite values).
        """
        df = self.data.loc[samples, categories]
        data = df.div(df.sum(axis=1), axis=0).mul(100, axis=0).to_numpy()
        finite_rows = np.isfinite(data).all(axis=1)
        if not finite_rows.all():
            invalid = [
                sample for sample, valid in zip(samples, finite_rows) if not valid
            ]
            raise ValueError(
                f'cannot normalize sample(s) {invalid}: zero row sum or '
                'non-finite values in the data'
            )
        return data, data.cumsum(axis=1)

    def draw(self, xlabel: Optional[str] = None,
             ylabel: Optional[str] = None,
             title: Optional[str] = None,
             samples: Optional[list[str]] = None,
             categories: Optional[list[str]] = None,
             height: Optional[float] = None, add_text: bool = True,
             precision: int = 1, threshold: float = 2):
        """Draw one stacked horizontal percentage bar per sample.

        Parameters
        ----------
        xlabel, ylabel : Optional[str], default None
            Axis labels.
        title : Optional[str], default None
            Title of the plot, drawn with the ``title`` styles entry.
        samples : Optional[list[str]], default None
            Samples (rows) to draw, in order (default: all).
        categories : Optional[list[str]], default None
            Categories (columns) to stack, in order (default: all).
        height : Optional[float], default None
            Bar height; overrides the ``barh`` styles value.
        add_text : bool, default True
            Print each category's percentage on its bar section.
        precision : int, default 1
            Decimal places of the printed percentages.
        threshold : float, default 2
            Do not print a percentage below this value (percent).

        Returns
        -------
        Axes

        Raises
        ------
        ValueError
            If a requested sample/category is unknown or duplicated, or a
            selected row cannot be normalized (zero row sum or non-finite
            values).
        """
        samples = self._resolve_names(samples, self.data.index, 'sample')
        categories = self._resolve_names(categories, self.data.columns, 'category')
        # the names are re-derived every draw, replacing the last draw's
        self._unregister_names('sample')
        self._unregister_names('category')
        for sample in samples:
            self._register_name(sample, 'sample')
        for category in categories:
            self._register_name(category, 'category')
        data, data_cumsum = self._resolve_composition(samples, categories)
        # the per-category fallback colors, in column order: the first colors
        # of the cycle, resampled only when the cycle has fewer colors than
        # there are categories
        cycle_colors = get_cmap_rgba(self.cmap)
        if len(cycle_colors) >= len(categories):
            cycle_colors = cycle_colors[:len(categories)]
        else:
            cycle_colors = get_cmap_rgba(self.cmap, len(categories))
        ax = self.draw_frame(
            styles={'figure': self._resolve_figure_options(len(samples))})
        sample_labels = [
            self.get_target_label(sample, 'sample') or sample
            for sample in samples
        ]
        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel, title=title,
                                  xticks=[], xticklabels=[],
                                  yticks=range(len(samples)),
                                  yticklabels=sample_labels,
                                  xlim=(0, 100))
        base_styles = self.get_target_styles('barh')
        if height is not None:
            base_styles['height'] = height
        bar_height = base_styles['height']
        # a bar as tall as (or taller than) the row spacing gets no margin
        padding = max(0.0, 1 - bar_height)
        ax.set_ylim(0 - bar_height / 2 - padding,
                    len(samples) - 1 + bar_height / 2 + padding)
        y = np.arange(len(samples))
        handles = {}
        for i, category in enumerate(categories):
            widths = data[:, i]
            starts = data_cumsum[:, i] - widths
            # the target-resolved styles carry the category's mapped color
            # and label; an unmapped category falls back to the cycle color
            # (an explicit user styles color wins over the cycle)
            barh_styles = self.get_target_styles(
                'barh', f'category.{category}', default_label=category)
            if height is not None:
                barh_styles['height'] = height
            barh_styles.setdefault('color', cycle_colors[i])
            handles[category] = ax.barh(y, widths, left=starts, **barh_styles)
            if add_text:
                text_styles = self.get_target_styles('value_text')
                text_styles.setdefault(
                    'color', self.get_text_color(*to_rgb(barh_styles['color'])))
                anchor_x, anchor_y = self.config['value_text_anchor']
                xpositions = starts + widths * anchor_x
                ypositions = anchor_y * bar_height - bar_height / 2
                for row, (x, value) in enumerate(zip(xpositions, widths)):
                    if value < threshold:
                        continue
                    ax.text(x, row + ypositions, to_string(value, precision),
                            **text_styles)
        self.update_legend_handles(handles)

        legend_kwargs = {}
        if self.get_target_styles('legend').get('ncol') == 'auto':
            legend_kwargs['ncol'] = len(categories)

        # render any framework-registered artists (add_hline, ...) before the legend
        self.finalize()
        if self.config['draw_legend']:
            self.draw_legend(ax, **legend_kwargs)

        return ax
