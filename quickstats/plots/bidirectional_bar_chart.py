from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from matplotlib import lines

from quickstats.core import mappings as mp
from quickstats.plots import AbstractPlot


class BidirectionalBarChart(AbstractPlot):
    """
    Plot paired up/down bars per category, for one or two datasets.

    Each category (a value of the x attribute) gets an upward and a downward
    bar (e.g. the +1 and -1 sigma variations), drawn as outlined bars,
    optionally with a filled error box around each bar tip. A second dataset
    overlays the first with a different line style. Two legends are drawn:
    the up/down variation legend, and, when two datasets are drawn, a
    dataset legend keyed by their line styles.

    The named targets follow ``<dataset>.<direction>``: datasets are
    ``primary`` and ``secondary``, directions ``up`` and ``down``, and the
    error boxes append ``error`` (``primary.up.error``). Colors resolve
    through `color_map` by direction (``up``, ``down``, ``up.error``,
    ``down.error``); labels through `label_map` (``up`` / ``down`` for the
    variation legend, the dataset names for the dataset legend); styles
    through `styles` / `styles_map` with the artist-qualified keys ``bar``,
    ``<dataset>.<direction>.bar``, ``error.bar`` and
    ``<dataset>.<direction>.error.bar``. The legend entries carry the
    canonical names ``up`` / ``down`` (the variation proxies, colored by
    direction with styles keys ``up.line`` / ``down.line``) and ``primary``
    / ``secondary`` (the dataset proxies — black lines carrying each
    dataset's bar line style, styles keys ``primary.line`` /
    ``secondary.line`` — labelled by the dataset names), ordered by
    ``LEGEND_ORDER``. With the ``merge_legend`` config option on (the
    default) one legend renders from the registry with the base ``legend``
    styles (top right, two columns, so the variation and dataset entries
    sit side by side); with it off, the variation and dataset legends draw
    separately with the ``updown.legend`` and ``dataset.legend`` styles
    entries. The bar handles also register in the registry under
    ``<dataset name>.<direction>`` (the dictionary key, or ``data`` for a
    single-dataframe input), unlabelled so they stay out of the legends.

    Parameters
    ----------
    data : pandas.DataFrame or dict of pandas.DataFrame
        The input data: one dataframe, or a dictionary of dataframes keyed
        by dataset name (at most two datasets are drawn; use the `targets`
        draw option to select).
    color_map : dict, optional
        Color overrides by target (``up``, ``down``, ``up.error``,
        ``down.error``).
    label_map : dict, optional
        Label overrides: ``up`` / ``down`` for the variation legend and
        per-dataset entries (keyed by dataset name) for the dataset legend.
    styles : dict or str, optional
        Style overrides, including the artist-qualified keys listed above.
    styles_map : dict, optional
        Per-domain style overrides, merged over `styles`.
    config : dict, optional
        Configuration overrides: ``merge_legend`` (default True) renders
        one combined legend from the registry; when False, the variation
        and dataset legends draw separately.
    config_map : dict, optional
        Per-domain configuration overrides.
    analysis_label_options : dict or str, optional
        Options for the analysis label block; not drawn when omitted.
    template : str or dict, optional
        A template configuration applied under the other options.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
    """

    STYLES = {
        'figure': {
            'figsize': (15.111, 4.333),
            'dpi': 200
        },
        'legend': {
            'fontsize': 15,
            'loc': 'upper right',
            'ncol': 2
        },
        'updown.legend': {
            'loc': 'upper right',
            'ncol': 1
        },
        'dataset.legend': {
            'loc': 'upper left',
            'ncol': 1
        },
        'axis': {
            'major_length': 12,
            'minor_length': 0,
            'major_width': 1,
            'minor_width': 0,
            'spine_width': 2,
            'labelsize': 15,
            'offsetlabelsize': 20,
            'tick_bothsides': False,
            'direction': 'out'
        },
        'ylabel': {
            'fontsize': 15,
            'loc': 'top',
            'labelpad': 10
        },
        'xticklabel': {
            'rotation': 90
        },
        'bar': {
            'linewidth': 2,
            'linestyle': '-',
            'alpha': 1,
            'fill': False
        },
        'secondary.up.bar': {
            'linestyle': '--'
        },
        'secondary.down.bar': {
            'linestyle': '--'
        },
        'error.bar': {
            'linewidth': 0,
            'linestyle': '-',
            'fill': True,
            'alpha': 0.7
        },
        'secondary.up.error.bar': {
            'alpha': 0.4
        },
        'secondary.down.error.bar': {
            'alpha': 0.4
        },
        # the legend proxy lines: a thick line per direction (colored via
        # the color map), a black line per dataset carrying its bar line
        # style
        'up.line': {
            'linewidth': 2.5
        },
        'down.line': {
            'linewidth': 2.5
        },
        'primary.line': {
            'linewidth': 2,
            'linestyle': '-',
            'color': 'k'
        },
        'secondary.line': {
            'linewidth': 2,
            'linestyle': '--',
            'color': 'k'
        }
    }

    COLOR_MAP = {
        'up': '#F16767',
        'down': '#537FE7',
        'up.error': '#F16767',
        'down.error': '#537FE7'
    }

    LABEL_MAP = {
        'up': r'+1$\sigma$',
        'down': r'-1$\sigma$'
    }

    LEGEND_ORDER = ('up', 'down', 'primary', 'secondary')

    CONFIG = {
        'merge_legend': True
    }

    def __init__(self,
                 data: Union[dict, pd.DataFrame],
                 color_map: Optional[dict[str, Any]] = None,
                 label_map: Optional[dict[str, str]] = None,
                 styles: Optional[Union[dict, str]] = None,
                 styles_map: Optional[dict[str, Any]] = None,
                 config: Optional[dict[str, Any]] = None,
                 config_map: Optional[dict[str, Any]] = None,
                 analysis_label_options: Optional[Union[dict, str]] = None,
                 template: Optional[Union[str, dict]] = None,
                 verbosity: Optional[Union[int, str]] = 'INFO'):
        super().__init__(data=data,
                         color_map=color_map,
                         label_map=label_map,
                         styles=styles,
                         styles_map=styles_map,
                         config=config,
                         config_map=config_map,
                         analysis_label_options=analysis_label_options,
                         template=template,
                         verbosity=verbosity)

    def parse_data(
        self,
        data: Union[dict, pd.DataFrame]
    ) -> Union[dict, pd.DataFrame]:
        """
        Validate and copy the input data.

        Parameters
        ----------
        data : pandas.DataFrame or dict of pandas.DataFrame
            One dataframe, or a dictionary of dataframes keyed by dataset
            name.

        Returns
        -------
        pandas.DataFrame or dict of pandas.DataFrame
            A copy of the input, in the form it was given.

        Raises
        ------
        TypeError
            If the input (or a dictionary value) is not a DataFrame.
        ValueError
            If a dictionary input is empty.
        """
        if isinstance(data, dict):
            if not data:
                raise ValueError('`data` must contain at least one dataset')
            for name, frame in data.items():
                if not isinstance(frame, pd.DataFrame):
                    raise TypeError(
                        f'dataset "{name}" must be a pandas DataFrame, '
                        f'got {type(frame).__name__}'
                    )
            return {name: frame.copy() for name, frame in data.items()}
        if isinstance(data, pd.DataFrame):
            return data.copy()
        raise TypeError(
            f'`data` must be a DataFrame or a dict of DataFrames, '
            f'got {type(data).__name__}'
        )

    def draw_single_data(self, ax, width: float,
                         x: np.ndarray,
                         yup: np.ndarray,
                         ydown: np.ndarray,
                         dataset: str,
                         yuperr: Optional[np.ndarray] = None,
                         ydownerr: Optional[np.ndarray] = None):
        """Draw one dataset's up/down bars (and error boxes) and return the
        (up, down) bar handles."""
        handles = {}
        for direction, y, yerr in (('up', yup, yuperr), ('down', ydown, ydownerr)):
            styles = self.get_target_styles('bar', f'{dataset}.{direction}')
            styles.pop('label', None)
            # the bars are outline-only: ax.bar's color feeds the face, so
            # the resolved color must also reach the edge
            if styles.get('color') is not None:
                styles.setdefault('edgecolor', styles['color'])
            handles[direction] = ax.bar(x, y, width=width, **styles)
            if yerr is not None:
                error_styles = self.get_target_styles(
                    'bar', f'{dataset}.{direction}.error')
                error_styles.pop('label', None)
                ax.bar(x, height=yerr * 2, bottom=y - yerr, width=width,
                       **error_styles)
        return handles['up'], handles['down']

    def get_selected_data(self, xattrib: str,
                          yupattrib: str, ydownattrib: str,
                          yuperrattrib: Optional[str] = None,
                          ydownerrattrib: Optional[str] = None,
                          targets: Optional[list[str]] = None,
                          merge_option: str = "intersection"):
        """
        Select and align the dataset(s) to draw.

        Parameters
        ----------
        xattrib : str
            The category column; becomes the common index.
        yupattrib, ydownattrib : str
            The up/down value columns.
        yuperrattrib, ydownerrattrib : str, optional
            The up/down error columns; both or neither.
        targets : list of str, optional
            One or two dataset names to draw (dictionary input only);
            defaults to all datasets, of which there must be at most two.
        merge_option : {'intersection', 'union'}, default 'intersection'
            How two datasets' categories are aligned: the common categories
            only, or all categories with missing values as zero.

        Returns
        -------
        list of (name, pandas.DataFrame)
            The selected datasets, indexed by category.
        """
        selected_data = []
        yattributes = [yupattrib, ydownattrib]
        if (yuperrattrib is not None) and (ydownerrattrib is not None):
            yattributes.extend([yuperrattrib, ydownerrattrib])

        def get_slim_df(name, df):
            frame = df.reset_index()
            missing = [attrib for attrib in (xattrib, *yattributes)
                       if attrib not in frame.columns]
            if missing:
                dataset = f'dataset "{name}"' if name else 'the input data'
                raise ValueError(
                    f'{dataset} is missing the column(s): {", ".join(missing)}'
                )
            return frame.set_index(xattrib)[yattributes]
        if targets is not None:
            if not isinstance(self.data, dict):
                raise RuntimeError('can not specify targets: input data is not a dictionary')
            n_target = len(targets)
            if n_target not in [1, 2]:
                raise ValueError('only one or two target(s) should be given')
            for target in targets:
                if target not in self.data:
                    raise RuntimeError(f'target "{target}" not found in input data')
            selected_data.append([targets[0], get_slim_df(targets[0], self.data[targets[0]])])
            if n_target == 2:
                selected_data.append([targets[1], get_slim_df(targets[1], self.data[targets[1]])])
        else:
            if isinstance(self.data, dict):
                n_data = len(self.data)
                if n_data > 2:
                    raise RuntimeError('targets must be specified for input data with more than 2 keys')
                for key, data in self.data.items():
                    selected_data.append([key, get_slim_df(key, data)])
            else:
                selected_data.append(['data', get_slim_df('', self.data)])
        if len(selected_data) == 2:
            if merge_option == "intersection":
                common_index = selected_data[0][1].index.intersection(selected_data[1][1].index)
                selected_data[0][1] = selected_data[0][1].loc[common_index]
                selected_data[1][1] = selected_data[1][1].loc[common_index]
            elif merge_option == "union":
                diff_index = selected_data[0][1].index.difference(selected_data[1][1].index)
                selected_data[1][1] = pd.concat([selected_data[1][1], selected_data[0][1].loc[diff_index]])
                selected_data[1][1].loc[diff_index, yattributes] = 0
                diff_index = selected_data[1][1].index.difference(selected_data[0][1].index)
                selected_data[0][1] = pd.concat([selected_data[0][1], selected_data[1][1].loc[diff_index]])
                selected_data[0][1].loc[diff_index, yattributes] = 0
                selected_data[1][1] = selected_data[1][1].sort_index()
                selected_data[0][1] = selected_data[0][1].sort_index()
            else:
                raise ValueError(f"unknown merge option: {merge_option}")
        if not len(selected_data[0][1].index):
            raise ValueError(
                'no categories to draw: the selected datasets share no common '
                'categories (consider merge_option="union")'
            )
        return selected_data

    def draw(self, xattrib: str,
             yupattrib: str, ydownattrib: str,
             yuperrattrib: Optional[str] = None,
             ydownerrattrib: Optional[str] = None,
             width: float = 1,
             xlabel: Optional[str] = None,
             ylabel: Optional[str] = None,
             ymax: Optional[float] = None,
             ymin: Optional[float] = None,
             xticklabel_rotation: Optional[float] = None,
             targets: Optional[list[str]] = None,
             merge_option: str = "intersection"):
        """
        Draw the chart.

        Parameters
        ----------
        xattrib : str
            The category column, drawn as the x tick labels.
        yupattrib, ydownattrib : str
            The up/down value columns.
        yuperrattrib, ydownerrattrib : str, optional
            The up/down error columns; both or neither. When given, a
            filled error box is drawn around each bar tip.
        width : float, default 1
            Bar width (the category spacing follows it).
        xlabel, ylabel : str, optional
            Axis labels.
        ymin, ymax : float, optional
            Y-axis range.
        xticklabel_rotation : float, optional
            Rotation of the category tick labels; overrides the
            ``xticklabel`` styles entry.
        targets : list of str, optional
            One or two dataset names to draw (dictionary input only).
        merge_option : {'intersection', 'union'}, default 'intersection'
            How two datasets' categories are aligned.

        Returns
        -------
        matplotlib.axes.Axes
            The drawn axis.
        """
        selected_data = self.get_selected_data(xattrib, yupattrib, ydownattrib,
                                               yuperrattrib=yuperrattrib,
                                               ydownerrattrib=ydownerrattrib,
                                               targets=targets,
                                               merge_option=merge_option)
        labels = selected_data[0][1].index.values
        n_label = len(labels)
        # one slot per category, half a slot of margin on each side
        x = width * np.arange(1, n_label + 1)

        ax = self.draw_frame()

        target_labels = []
        for i, (label, data) in enumerate(selected_data):
            yup, ydown = data[yupattrib].values, data[ydownattrib].values
            if (yuperrattrib is not None) and (ydownerrattrib is not None):
                yuperr, ydownerr = data[yuperrattrib].values, data[ydownerrattrib].values
            else:
                yuperr, ydownerr = None, None
            dataset = 'primary' if i == 0 else 'secondary'
            handle_up, handle_down = self.draw_single_data(
                ax, width, x,
                yup=yup,
                ydown=ydown,
                yuperr=yuperr,
                ydownerr=ydownerr,
                dataset=dataset)
            # registered for registry consumers, unlabelled so they stay
            # out of the legends (the canonical proxies carry the labels)
            self.update_legend_handles(
                {'up': handle_up, 'down': handle_down},
                domain=label, ax=ax)
            target_labels.append(label)

        xticklabel_styles = self.get_target_styles('xticklabel')
        if xticklabel_rotation is not None:
            xticklabel_styles['rotation'] = xticklabel_rotation
        combined_styles = mp.concat(
            (self.styles, {'xticklabel': xticklabel_styles}), copy=True)
        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel,
                                  xlim=(0, width * (n_label + 1)),
                                  xticks=list(x),
                                  xticklabels=list(labels),
                                  combined_styles=combined_styles)
        self.set_axis_range(ax, ymin=ymin, ymax=ymax)

        # render any framework-registered artists (add_hline, ...) before the legends
        self.finalize()

        # the canonical legend entries: the variation proxies and, for a
        # two-dataset draw, the dataset proxies
        updown_handles, updown_labels = self._make_direction_handles()
        self.update_legend_handles(
            dict(zip(('up', 'down'), updown_handles)), ax=ax,
            labels=dict(zip(('up', 'down'), updown_labels)))
        if len(target_labels) == 2:
            dataset_handles, dataset_labels = self._make_dataset_handles(target_labels)
            self.update_legend_handles(
                dict(zip(('primary', 'secondary'), dataset_handles)), ax=ax,
                labels=dict(zip(('primary', 'secondary'), dataset_labels)))

        if self.config['merge_legend']:
            self.draw_legend(ax)
        else:
            updown_styles = self.get_target_styles('legend', 'updown')
            legend_updown = self.draw_legend(ax, targets=['up', 'down'],
                                             **updown_styles)
            if len(target_labels) == 2:
                dataset_styles = self.get_target_styles('legend', 'dataset')
                self.draw_legend(ax, targets=['primary', 'secondary'],
                                 **dataset_styles)
                if legend_updown is not None:
                    # the second draw_legend call replaces the official
                    # legend; re-attach the variation legend as an artist
                    ax.add_artist(legend_updown)
        return ax

    def _make_direction_handles(self) -> tuple[list, list]:
        """Build the variation-legend proxies: a thick line per direction,
        colored and labelled through the maps (styles keys ``up.line`` /
        ``down.line``)."""
        handles = []
        labels = []
        for direction in ('up', 'down'):
            # the target-resolved styles carry the mapped color and label;
            # the label feeds the legend text, not the proxy artist
            line_styles = self.get_target_styles('line', direction)
            labels.append(line_styles.pop('label', None) or self.get_target_label(direction))
            handles.append(lines.Line2D([0], [0], **line_styles))
        return handles, labels

    def _make_dataset_handles(self, names: list[str]) -> tuple[list, list]:
        """Build the dataset-legend proxies: a black line per dataset
        carrying its bar line style (styles keys ``primary.line`` /
        ``secondary.line``), labelled by the dataset name through the
        label map."""
        handles = []
        labels = []
        for dataset, name in zip(('primary', 'secondary'), names):
            line_styles = self.get_target_styles('line', dataset)
            line_styles.pop('label', None)
            handles.append(lines.Line2D([0], [0], **line_styles))
            labels.append(self.get_target_label(name) or name)
        return handles, labels
