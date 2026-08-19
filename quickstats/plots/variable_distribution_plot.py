from typing import Optional, Union, Any, TypeVar
from collections.abc import Sequence
from collections import defaultdict
from copy import deepcopy

import pandas as pd
import numpy as np

from matplotlib.axes import Axes

from quickstats.core import mappings as mp
from quickstats.core.typing import is_indexable_sequence
from quickstats.utils.common_utils import remove_duplicates
from quickstats.maths.histograms import HistComparisonMode
from quickstats.concepts import Histogram1D, StackedHistogram
from .core import PlotFormat, ErrorDisplayFormat
from .colors import ColorType, ColormapType
from .histogram_plot import HistogramPlot
from quickstats.plots.core import as_dataframe

T = TypeVar('T')

def _merge_styles(
    styles_map: dict[str, dict[str, Any]],
    primary_key: Optional[str] = None,
    use_sequence_options: bool = True
) -> dict[str, Any]:
    """
    Merge style dictionaries from multiple targets into a single style dictionary.

    Parameters
    ----------
    styles_map : Dict[str, Dict[str, Any]]
        A mapping from target names to their style dictionaries
    primary_key : Optional[str], optional
        The key of the primary target whose styles should be prioritized
    use_sequence_options : bool, optional
        Whether to collect sequence options (like 'color', 'label') into lists

    Returns
    -------
    Dict[str, Any]
        A merged style dictionary

    Raises
    ------
    ValueError
        If inconsistent style values or missing required options are found
    """
    sequence_options = ["color", "label"]

    if primary_key is not None:
        merged_styles = deepcopy(styles_map[primary_key])
    else:
        merged_styles = {}
        for target, styles in styles_map.items():
            styles = deepcopy(styles)
            for key, value in styles.items():
                if key in sequence_options:
                    continue
                if key in merged_styles and merged_styles[key] != value:
                    targets = list(styles_map)
                    raise ValueError(
                        f"Inconsistent values for option '{key}' among targets: "
                        f"{', '.join(targets)}"
                    )
                merged_styles[key] = value

    if use_sequence_options:
        for option in sequence_options:
            merged_styles[option] = [styles.get(option) for styles in styles_map.values()]
            if None in merged_styles[option]:
                missing_targets = [
                    target for target, styles in styles_map.items()
                    if styles.get(option) is None
                ]
                raise ValueError(
                    f"Missing '{option}' for targets: {', '.join(missing_targets)}"
                )

    return merged_styles

class VariableDistributionPlot(HistogramPlot):
    """
    Plot variable distributions from one or more samples, with optional stacking, error display, and comparison (ratio/difference) panels.
    """

    # the samples are dataframes, histogrammed at draw time, where the parent
    # takes histograms
    parse_dataset = staticmethod(as_dataframe)

    COLOR_CYCLE = "default"

    STYLES = {
        "hist": {
            'histtype': 'step',
            'linestyle': '-',
            'linewidth': 2
        },
        'errorbar': {
            'marker': 'o',
            'markersize': 10,
            'linestyle': 'none',
            'linewidth': 0,
            'elinewidth': 2,
            'capsize': 0,
            'capthick': 0
        },
        'fill_between': {
            'alpha': 0.5,
            'color': 'gray'
        },
        "bar": {
            'linewidth': 0,
            'alpha': 0.5,
            'color': 'gray'
        }
    }

    CONFIG = {
        'plot_format': 'hist',
        'error_format': 'shade',
        'comparison_mode': 'ratio',
        'error_on_top': True,
        'show_xerr': False,
        'inherit_color': True,
        'combine_stacked_error': False,
        'polygon_legend_handle': 'line',
        'isolate_error_legend': False,
        'stacked_object_id': 'stacked_{index}',
    }

    CONFIG_MAP = {
        'comparison': {
            'plot_format': 'errorbar',
            'error_format': 'errorbar'
        }
    }

    def __init__(
        self,
        data: Union[pd.DataFrame, dict[str, pd.DataFrame]],
        plot_options: Optional[dict[str, dict[str, Any]]] = None,
        color_map: Optional[dict[str, ColorType]] = None,
        color_cycle: Optional[ColormapType] = None,
        label_map: Optional[dict[str, str]] = None,
        styles: Optional[Union[dict[str, Any], str]] = None,
        styles_map: Optional[dict[str, Union[dict[str, Any], str]]] = None,
        config: Optional[dict[str, Any]] = None,
        config_map: Optional[dict[str, dict[str, Any]]] = None,
        template: Optional[Union[dict, str]] = None,
        figure_index: Optional[int] = None,
        verbosity: Union[int, str] = 'INFO'
    ) -> None:
        """
        Initialize the VariableDistributionPlot.

        Parameters
        ----------
        data : Union[pd.DataFrame, Dict[str, pd.DataFrame]]
            Input dataframe(s). If dictionary, maps sample names to dataframes
        plot_options : Optional[Dict[str, Dict[str, Any]]], optional
            A dictionary containing the plot options for various group of samples.
            It should be of the form
            { <sample_group>:
              {
                "samples": <list of sample names>,
                "weight_scale": <scale factor>,
                "styles" : <matplotlib artist options>,
                "error_styles": <matplotlib artist options>,
                "plot_format": "hist" or "errorbar",
                "error_format": "errorbar", "fill" or "shade"
                "show_error": True or False,
                "primary": True or False,
                "stack_index": <stack index>,
                "mask_condition": <callable or tuple of 2 floats>
              }
            }

            "styles" should match the options available in mpl.hist if
            `plot_format` = "hist" or mpl.errorbar if `plot_format` = "errorbar"

            "error_styles" should match the options available in mpl.errorbar if
            `error_format` = "errorbar", mpl.bar if `error_format` = "shade" or
            mpl.fill_between if `error_format` = "fill"

            (optional) "weight_scale" scales the weights of the given group of
            samples by the given factor

            (optional) "plot_format" selects the matplotlib artist that
            draws the variable distribution; allowed formats are "hist"
            or "errorbar"; by default the internal value from
            config['plot_format'] is used

            (optional) "error_format" selects the matplotlib artist that
            draws the error information; allowed formats are "errorbar",
            "fill" or "shade"; by default a target with `plot_format` =
            "errorbar" uses "errorbar" and other formats use the internal
            value from config['error_format']

            (optional) "show_error" specifies whether to show the errorbar/
            errorbands for this target

            (optional) "stack_index" groups targets for stacking: sample
            groups with the same stack index are stacked; only used when
            `plot_format` = "hist" and the draw method is called with the
            `stack` option set to True; by default a stack index of 0 is
            assigned. A stack of more than one target is an object of its
            own, named by config['stacked_object_id'] ('stacked_{index}',
            so 'stacked_0' for the default index), and its styles, color
            and label resolve under that name; with
            config['combine_stacked_error'] the one band covering the
            stack is 'stacked_0.error', since the combined error belongs
            to the stack rather than to any target within it

            (optional) "mask_condition" masks portion(s) of the data in
            the plot; in case of a 2-tuple, it gives the (start, end)
            bin range of data to hide; in case of a callable, it takes
            the bin_centers (x) and bin_content (y) of the histogram
            and returns a boolean array marking the locations of the
            histogram to hide

            Note: If "samples" is not given, it defaults to [<sample_group>]

            Note: A key that matches a sample name configures that sample
            alone, and its "samples" entry, if given, may only name that
            same sample. Any other key defines a new group; a group name
            may not contain '.' or '*', so a display string with such
            characters belongs in `label_map` rather than in the key.

            Note: If both `plot_format` and `error_format` are errorbar, "styles"
            is used instead of "error_styles" for the error styles
        color_map : Optional[Dict[str, ColorType]], optional
            Color overrides by target name
        label_map : Optional[Dict[str, str]], optional
            Mapping from target names to display labels
        color_cycle : Optional[ColormapType], optional
            Color cycle for plotting
        styles : Optional[Union[Dict[str, Any], str]], optional
            Global styles for plot artists
        styles_map : Optional[Dict[str, Union[Dict[str, Any], str]]], optional
            Target-specific style overrides
        config : Optional[Dict[str, Any]], optional
            Configuration parameters
        config_map : Optional[Dict[str, Dict[str, Any]]], optional
            Target-specific configuration updates
        template : dict or str, optional
            Template configuration merged beneath the explicit options
        figure_index : Optional[int], optional
            Index of the matplotlib figure to draw on
        verbosity : Union[int, str], optional
            Logging verbosity level, by default 'INFO'
        """
        self.plot_options = plot_options
        super().__init__(
            data=data,
            color_map=color_map,
            color_cycle=color_cycle,
            styles=styles,
            styles_map=styles_map,
            label_map=label_map,
            config=config,
            config_map=config_map,
            template=template,
            figure_index=figure_index,
            verbosity=verbosity
        )

    def register_data_names(self, data: Any) -> None:
        """
        Register the names introduced by `data`: the sample names, then
        the sample-group keys of ``plot_options``.

        A key that matches a sample name configures that sample alone and
        introduces no name of its own; if it carries a "samples" entry,
        the entry may only name that same sample, since a group of other
        samples hiding behind a sample's name would be ambiguous. Any
        other key is registered as a sample group and may not contain
        '.' or '*': those characters carry meaning in styling keys, so a
        group named with them would silently take another entry's styles
        or labels. The display string for a group belongs in a
        ``label_map`` value, not in the key.

        Parameters
        ----------
        data : Any
            The parsed data, as :meth:`parse_data` returned it.
        """
        self._unregister_names('group')
        super().register_data_names(data)
        samples = set(data) if isinstance(data, dict) else set()
        for name, options in (self.plot_options or {}).items():
            if name in samples:
                declared = (
                    options.get('samples') if isinstance(options, dict)
                    else None
                )
                if declared is not None and list(declared) != [name]:
                    raise ValueError(
                        f"plot_options key {name!r} names a loaded sample, "
                        f"so its entry is per-sample options and its "
                        f"'samples' may only be [{name!r}], got "
                        f"{list(declared)!r}; give a group of different "
                        f"samples its own clean key and put the display "
                        f"string in a label_map value."
                    )
            else:
                self._register_name(name, 'group')

    def resolve_datasets(
        self,
        datasets: Optional[list[str]] = None,
        plot_options: Optional[dict[str, dict[str, Any]]] = None
    ) -> list[Optional[str]]:
        """
        Resolve the datasets to be plotted.

        A drawn dataset may be a sample-group key defined in `plot_options`
        rather than a name of the input data, so an explicit selection is
        validated against both: every name must be a dataset name or a
        sample-group key, with no duplicates. With no selection, dict-form
        data draws every sample-group key plus every ungrouped sample;
        single-frame data draws its one unnamed dataset.

        Parameters
        ----------
        datasets : Optional[List[str]], optional
            List of dataset (or sample-group) names
        plot_options : Optional[Dict[str, Dict[str, Any]]], optional
            Plot options dictionary

        Returns
        -------
        List[Optional[str]]
            List of resolved dataset names

        Raises
        ------
        ValueError
            If a selection is given when the data is a single unnamed
            dataset, or names an unknown dataset/sample group or a
            duplicate
        """
        if self.is_single_data():
            # the base rejects a selection over single-frame data
            return super().resolve_datasets(datasets)

        if datasets is not None:
            known = self.dataset_names
            if plot_options is not None:
                known.extend(key for key in plot_options if key not in known)
            return self._resolve_selection(datasets, known, 'dataset or sample group')

        all_samples = self.dataset_names
        if plot_options is None:
            return all_samples

        datasets = []
        grouped_samples = set()
        for key, options in plot_options.items():
            datasets.append(key)
            samples = options.get("samples", [key])
            grouped_samples |= set(samples)

        datasets.extend([sample for sample in all_samples if sample not in grouped_samples])

        return datasets

    def resolve_plot_options(
        self,
        plot_options: Optional[dict[str, dict[str, Any]]] = None,
        targets: Optional[list[str]] = None,
        stacked: bool = False,
        show_error: bool = True,
    ) -> dict[str, dict[str, Any]]:
        """
        Resolve plot options for the given targets.

        Parameters
        ----------
        plot_options : Optional[Dict[str, Dict[str, Any]]], optional
            Plot options dictionary
        targets : Optional[List[str]], optional
            List of target names
        stacked : bool, optional
            Whether to stack the plots
        show_error : bool, optional
            Fallback for each target's ``'show_error'`` option (whether to
            display errors), by default True

        Returns
        -------
        Dict[str, Dict[str, Any]]
            Resolved plot options

        Raises
        ------
        RuntimeError
            If no targets to draw
        ValueError
            If no samples specified for a target or duplicate samples found
        """
        targets = self.resolve_datasets(targets, plot_options)
        if not targets:
            raise RuntimeError('No targets to draw')

        plot_options = plot_options or {}
        resolved_plot_options = {}

        for target in targets:
            options = deepcopy(plot_options.get(target, {}))
            options.setdefault('samples', [target])
            options.setdefault('primary', False)
            options.setdefault('weight_scale', None)
            options.setdefault('stack_index', 0)
            options.setdefault('mask_condition', None)
            options.setdefault('show_error', show_error)

            if not options['samples']:
                raise ValueError(f'No samples specified for target "{target}"')
            if len(set(options['samples'])) != len(options['samples']):
                raise ValueError(f'Found duplicated samples for target "{target}": {options["samples"]}')

            plot_format = PlotFormat.parse(options.get('plot_format', self.config['plot_format']))
            # resolve the base artist styles through the framework so the
            # styles_map domain cascade and the color_map / label_map
            # injection apply, then layer the per-target plot_options on top
            base_plot_styles = self.get_target_styles(
                plot_format.artist, target, default_label=target)
            styles = mp.concat((base_plot_styles, options.get('styles', {})), copy=True)
            if 'color' not in styles:
                # the cycle advances only for a target that takes a color from
                # it, so a mapped or explicitly styled target does not consume
                # the color the next unmapped one draws
                styles['color'] = self.get_next_color()

            error_format = ErrorDisplayFormat.parse(
                options.get(
                    'error_format',
                    'errorbar' if plot_format == 'errorbar' else self.config['error_format']
                )
            )

            # base error styles (styles['bar']/['fill_between']/['errorbar']) are
            # merged underneath at the draw sites; injecting them here would trip
            # the cross-target consistency check for stacked targets
            error_styles = mp.concat(({}, options.get('error_styles', {})), copy=True)
            error_target = self.label_map.format(target, 'error')
            error_styles.setdefault(
                'label', self.get_target_label('error', target) or error_target)

            options.update({
                'plot_format': plot_format,
                'error_format': error_format,
                'styles': styles,
                'error_styles': error_styles
            })
            resolved_plot_options[target] = options

        final_plot_options = {}
        if not stacked:
            for target in targets:
                options = {'components': {}}
                for key in ['plot_format', 'error_format', 'styles', 'error_styles', 'show_error']:
                    options[key] = resolved_plot_options[target].pop(key)
                options['components'][target] = resolved_plot_options.pop(target)
                final_plot_options[target] = options
            return final_plot_options

        target_map = defaultdict(list)
        for target in targets:
            stack_index = resolved_plot_options[target]['stack_index']
            target_map[stack_index].append(target)

        for index, targets_group in target_map.items():
            options = {}
            components = {target: resolved_plot_options.pop(target) for target in targets_group}
            options['components'] = components

            if len(targets_group) == 1:
                primary_target = targets_group[0]
            else:
                primary_target = next(
                    (t for t in targets_group if components[t]['primary']),
                    None
                )

            if len([t for t in targets_group if components[t]['primary']]) > 1:
                raise RuntimeError(
                    f'Multiple primary targets found with stack index: {index}'
                )

            for format_type in ['plot', 'error']:
                key = f'{format_type}_format'
                format_map = {t: components[t].pop(key) for t in targets_group}
                if primary_target is None:
                    if len(set(format_map.values())) > 1:
                        raise RuntimeError(
                            f'Inconsistent {format_type} format for targets with stack index: {index}'
                        )
                    options[key] = next(iter(format_map.values()))
                else:
                    options[key] = format_map[primary_target]

            # Only one target, no need to stack
            if len(components) == 1:
                target = targets_group[0]
            else:
                target = self.config["stacked_object_id"].format(index=index)

            styles_map = {t: components[t].pop('styles') for t in targets_group}
            combine_stacked_error = self.config['combine_stacked_error']
            use_sequence_options = len(components) > 1
            styles = _merge_styles(
                styles_map, primary_target,
                use_sequence_options=use_sequence_options
            )
            styles = mp.concat((styles, self.get_target_styles(options['plot_format'].artist, target, merge=False)))
            error_styles_map = {}
            for t in targets_group:
                member_error = components[t].pop('error_styles')
                # a stack member's plot colour is fixed at resolve time (the
                # stacked artist takes the colour list), so its error inherits
                # that same colour here; the drawn stack realizes exactly it
                if self.get_target_config('inherit_color', t):
                    member_error.setdefault('color', styles_map[t].get('color'))
                error_styles_map[t] = member_error
            use_sequence_options &= not combine_stacked_error
            error_styles = _merge_styles(
                error_styles_map, primary_target,
                use_sequence_options=use_sequence_options
            )
            error_styles = mp.concat((error_styles, self.get_target_styles(options['error_format'].artist, target, merge=False)))
            if combine_stacked_error:
                # one band covers the whole stack, so it belongs to the stack
                # rather than to any target within it and is named by the stack
                # (config['stacked_object_id'])
                error_styles['label'] = (
                    self.get_target_label('error', target) or f'{target}.error')
            options.update({
                'styles': styles,
                'error_styles': error_styles
            })
            final_plot_options[target] = options
        return final_plot_options

    def resolve_comparison_options(
        self,
        comparison_options: Optional[dict[str, Any]] = None,
        plot_options: Optional[dict[str, dict[str, Any]]] = None
    ) -> Optional[dict[str, Any]]:
        """
        Resolve comparison options for the plot.

        Parameters
        ----------
        comparison_options : Dict[str, Any]], optional
            Comparison options dictionary
        plot_options : Dict[str, Dict[str, Any]], optional
            Plot options dictionary

        Returns
        -------
        Optional[Dict[str, Any]]
            Resolved comparison options, or None if not provided
        """
        if comparison_options is None:
            return None

        plot_options = plot_options or {}
        comparison_options = deepcopy(comparison_options)
        comparison_options.setdefault('mode', self.config['comparison_mode'])

        if not callable(comparison_options['mode']):
            comparison_options['mode'] = HistComparisonMode.parse(comparison_options['mode'])

        default_plot_format = comparison_options.get('plot_format', self.get_target_config('plot_format', 'comparison'))
        default_error_format = comparison_options.get('error_format', self.get_target_config('error_format', 'comparison'))

        components = comparison_options['components']
        if not isinstance(components, list):
            components = [components]
            comparison_options['components'] = components

        def get_target_color(target: str, style_type: str) -> Optional[str]:
            if target in plot_options:
                return plot_options[target][style_type].get('color')
            for _, options in plot_options.items():
                names = list(options['components'].keys())
                if target not in names:
                    continue
                color = options[style_type].get('color')
                if isinstance(color, list):
                    return color[names.index(target)]
                return color
            return None

        inherit_color = self.config['inherit_color']
        for component in components:
            for required in ('target', 'reference'):
                if required not in component:
                    raise ValueError(
                        f'comparison component is missing the "{required}" key'
                    )
            # a per-component mode overrides the top-level default
            component.setdefault('mode', comparison_options['mode'])
            plot_format = PlotFormat.parse(component.get('plot_format', default_plot_format))
            error_format = ErrorDisplayFormat.parse(component.get('error_format', default_error_format))

            component.update({
                'plot_format': plot_format,
                'error_format': error_format
            })
            if component['plot_format'] != PlotFormat.ERRORBAR:
                raise ValueError('`plot_format` must be ERRORBAR for comparison options')
            component.setdefault('styles', {})
            component.setdefault('error_styles', {})

            if inherit_color:
                for key in ['styles', 'error_styles']:
                    component[key].setdefault(
                        'color',
                        get_target_color(component['target'], key)
                    )
                    if is_indexable_sequence(component[key]['color']):
                        component[key].pop('color')

        return comparison_options

    def get_relevant_samples(
        self,
        plot_options: dict[str, dict[str, Any]]
    ) -> list[str]:
        """
        Get all relevant samples from the plot options.

        Parameters
        ----------
        plot_options : Dict[str, Dict[str, Any]]
            Plot options dictionary

        Returns
        -------
        List[str]
            List of relevant sample names
        """
        relevant_samples = []
        for options in plot_options.values():
            for component in options['components'].values():
                relevant_samples.extend(component['samples'])
        return remove_duplicates(relevant_samples)

    def resolve_legend_order(
        self,
        plot_options: dict[str, dict[str, Any]]
    ) -> list[str]:
        """
        Resolve the order of legend entries.

        Parameters
        ----------
        plot_options : Dict[str, Dict[str, Any]]
            Plot options dictionary

        Returns
        -------
        List[str]
            List of legend keys in the desired order
        """
        legend_order = []
        combine_stacked_error = self.config['combine_stacked_error']
        isolate_error_legend = self.config['isolate_error_legend']

        for target, options in plot_options.items():
            if len(options['components']) == 1:
                legend_order.append(target)
                if isolate_error_legend:
                    legend_order.append(f'{target}.error')
            else:
                for subtarget in options['components'].keys():
                    legend_order.append(f'{target}.{subtarget}')
                    if isolate_error_legend:
                        legend_order.append(f'{target}.{subtarget}.error')
                if combine_stacked_error:
                    legend_order.append(f'{target}.error')

        return legend_order

    def get_sample_data(
        self,
        samples: list[str],
        column_name: str,
        variable_scale: Optional[float] = None,
        weight_scale: Optional[float] = None,
        weight_name: Optional[str] = None,
        selection: Optional[str] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Get sample data and weights for the given samples.

        Parameters
        ----------
        samples : List[str]
            List of sample names
        column_name : str
            Name of the variable column
        variable_scale : Optional[float], optional
            Factor to scale the variable values
        weight_scale : Optional[float], optional
            Factor to scale the weights
        weight_name : Optional[str], optional
            Name of the weight column
        selection : Optional[str], optional
            Selection query to filter the data

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Tuple containing the variable data and corresponding weights
        """
        df = pd.concat(
            [self.get_dataset(sample, copy=False) for sample in samples],
            ignore_index=True
        )

        if selection is not None:
            df = df.query(selection)

        x = df[column_name].values
        if variable_scale is not None:
            x = x * variable_scale

        weights = df[weight_name].values if weight_name is not None else np.ones_like(x)
        if weight_scale is not None:
            weights = weights * weight_scale

        return x, weights

    def deduce_bin_range(
        self,
        samples: list[str],
        column_name: str,
        variable_scale: Optional[float] = None
    ) -> tuple[float, float]:
        """
        Deduce bin range based on variable ranges from multiple samples.

        Parameters
        ----------
        samples : List[str]
            List of sample names
        column_name : str
            Name of the variable column
        variable_scale : Optional[float], optional
            Factor to scale the variable values

        Returns
        -------
        Tuple[float, float]
            The minimum and maximum values across all samples
        """
        xmin, xmax = np.inf, -np.inf

        for sample in samples:
            df = self.get_dataset(sample, copy=False)
            x = df[column_name].values
            if variable_scale is not None:
                x = x * variable_scale
            xmin = min(xmin, np.nanmin(x))
            xmax = max(xmax, np.nanmax(x))

        return xmin, xmax

    def draw_single_target(
        self,
        ax: Axes,
        target: str,
        components: dict[str, dict[str, Any]],
        column_name: str,
        hist_options: dict[str, Any],
        plot_format: Union[str, PlotFormat] = 'hist',
        error_format: Union[str, ErrorDisplayFormat] = 'shade',
        show_error: bool = True,
        styles: Optional[dict[str, Any]] = None,
        masked_styles: Optional[dict[str, Any]] = None,
        error_styles: Optional[dict[str, Any]] = None,
        variable_scale: Optional[float] = None,
        weight_name: Optional[str] = None,
        selection: Optional[str] = None,
    ) -> None:
        """
        Draw a single target on the plot.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axis on which to draw the plot.
        target : str
            The target name.
        components : Dict
            Components of the target.
        column_name : str
            Name of the variable column.
        hist_options : Dict
            Histogram options.
        plot_format : Union[PlotFormat, str], optional
            Format for plotting the histogram, by default 'hist'.
        error_format : Union[ErrorDisplayFormat, str], optional
            Format for plotting the error, by default 'shade'.
        show_error : bool, optional
            Whether to evaluate and display the histogram error, by default True.
        styles : Dict, optional
            Styling options for the plot, by default None.
        masked_styles : Dict, optional
            Styling options for the masked section of a masked histogram,
            by default None.
        error_styles : Dict, optional
            Styling options for the error representation, by default None.
        variable_scale : float, optional
            Factor to scale the variable values, by default None.
        weight_name : str, optional
            Name of the weight column, by default None.
        selection : str, optional
            Selection query to filter the data, by default None.
        """
        def get_histogram(options: dict[str, Any]) -> Histogram1D:
            samples = options['samples']
            weight_scale = options.get('weight_scale')
            mask_condition = options.get('mask_condition')
            evaluate_error = options.get('show_error', True)
            x, weights = self.get_sample_data(
                samples,
                column_name,
                selection=selection,
                variable_scale=variable_scale,
                weight_scale=weight_scale,
                weight_name=weight_name
            )
            histogram = Histogram1D.create(
                x, weights,
                evaluate_error=show_error and evaluate_error,
                error_mode='auto',
                **hist_options
            )
            if mask_condition is not None:
                histogram.mask(mask_condition)

            return histogram

        # Handle stacked histograms
        if len(components) > 1:
            histograms = {
                subtarget: get_histogram(options)
                for subtarget, options in components.items()
            }
            histogram = StackedHistogram(histograms)

            if hist_options.get('normalize'):
                density = hist_options.get('divide_bin_width', False)
                histogram.normalize(density=density, inplace=True)

            self.histograms.update(histograms)
        else:
            options = next(iter(components.values()))
            histogram = get_histogram(options)

        self.draw_histogram_data(
            ax,
            histogram,
            plot_format=plot_format,
            error_format=error_format,
            styles=styles,
            masked_styles=masked_styles,
            error_styles=error_styles,
            domain=target
        )

    def draw(
        self,
        column_name: str,
        weight_name: Optional[str] = None,
        datasets: Optional[list[str]] = None,
        selection: Optional[str] = None,
        xlabel: Optional[str] = None,
        ylabel: Optional[str] = None,
        unit: Optional[str] = None,
        bins: Union[int, Sequence[float]] = 25,
        bin_range: Optional[Sequence[float]] = None,
        clip_weight: bool = True,
        underflow: bool = False,
        overflow: bool = False,
        divide_bin_width: bool = False,
        normalize: bool = True,
        show_error: bool = True,
        stacked: bool = False,
        xmin: Optional[float] = None,
        xmax: Optional[float] = None,
        ymin: Optional[float] = None,
        ymax: Optional[float] = None,
        ypad: float = 0.3,
        variable_scale: Optional[float] = None,
        logx: bool = False,
        logy: bool = False,
        comparison_options: Optional[dict[str, Any]] = None,
        legend_order: Optional[list[str]] = None
    ) -> Union[Axes, tuple[Axes, Axes]]:
        """
        Draw the plot with specified parameters.

        Parameters
        ----------
        column_name : str
            Name of the variable in the dataframe(s).
        weight_name : str, optional
            Name of the weight column, by default None.
        datasets : List[str], optional
            List of datasets (or sample-group keys from `plot_options`) to
            be included in the plot, by default None (i.e. all are
            included).
        selection : str, optional
            Filter the data with the given selection (a boolean expression), by default None.
            The selection is applied before any variable scaling.
        xlabel : str, optional
            Label of x-axis, by default None (no label).
        ylabel : str, optional
            Label of y-axis; defaults to the configured ``default_ylabel``
            template ('Fraction of Events / {bin_width:.2g}{space}{unit}'
            when normalized).
        unit : str, optional
            Unit of the variable, by default None.
        bins : Union[int, Sequence], optional
            Number of bins or bin edges, by default 25.
        bin_range : Sequence, optional
            Range of histogram bins, by default None.
        clip_weight : bool
            If True, ignore data outside given range when evaluating total weight used in normalization, by default True.
        underflow : bool
            Include underflow data in the first bin, by default False.
        overflow : bool
            Include overflow data in the last bin, by default False.
        divide_bin_width : bool
            Divide each bin by the bin width, by default False.
        normalize : bool
            Normalize the sum of weights to one, by default True.
        show_error : bool
            Whether to display data error, by default True.
        stacked : bool
            Do a stacked plot, by default False.
        xmin : float, optional
            Minimum range of x-axis, by default None.
        xmax : float, optional
            Maximum range of x-axis, by default None.
        ymin : float, optional
            Minimum range of y-axis, by default None.
        ymax : float, optional
            Maximum range of y-axis, by default None.
        ypad : float, optional
            Fraction of the y-axis to pad, by default 0.3.
            Ignored if ymax is set.
        variable_scale : float, optional
            Rescale variable values by a factor, by default None.
        logx : bool, optional
            Use log scale for x-axis, by default False.
        logy : bool, optional
            Use log scale for y-axis, by default False.
        comparison_options : Dict, optional
            Instructions for making comparison plots, by default None: a
            dictionary whose "components" key carries the comparison
            pair(s), each a dict with "target" and "reference" keys (a
            single dict or a list of them); other keys ("mode",
            "plot_format", "error_format") set defaults for every
            component.
        legend_order : List[str], optional
            Order of legend labels, by default None.

        Returns
        -------
        Axes or Tuple[Axes, Axes]
            Axes object(s) for the plot. If comparison is drawn, returns a tuple of axes.

        Raises
        ------
        RuntimeError
            If no targets to draw.
        """
        plot_options = self.resolve_plot_options(
            self.plot_options,
            targets=datasets,
            stacked=stacked,
            show_error=show_error,
        )
        comparison_options = self.resolve_comparison_options(
            comparison_options,
            plot_options
        )

        relevant_samples = self.get_relevant_samples(plot_options)
        if not relevant_samples:
            raise RuntimeError('No targets to draw')

        if comparison_options is not None:
            ax, ax_ratio = self.draw_frame(frametype='ratio', logx=logx, logy=logy)
        else:
            ax = self.draw_frame(frametype='single', logx=logx, logy=logy)

        if bin_range is None and isinstance(bins, int):
            bin_range = self.deduce_bin_range(
                relevant_samples,
                column_name,
                variable_scale=variable_scale
            )
            self.stdout.info(
                f"Using deduced bin range ({bin_range[0]:.3f}, {bin_range[1]:.3f})"
            )

        self.reset_metadata()
        hist_options = {
            "bins": bins,
            "bin_range": bin_range,
            "underflow": underflow,
            "overflow": overflow,
            "normalize": normalize,
            "clip_weight": clip_weight,
            "divide_bin_width": divide_bin_width
        }

        data_options = {
            'column_name': column_name,
            'weight_name': weight_name,
            'variable_scale': variable_scale,
            'selection': selection
        }

        for target, options in plot_options.items():
            self.draw_single_target(
                ax,
                target=target,
                hist_options=hist_options,
                **options,
                **data_options
            )

        xlabel = self.resolve_xlabel(
            xlabel=xlabel,
            unit=unit
        )
        ylabel = self.resolve_ylabel(
            ylabel=ylabel,
            unit=unit,
            normalize=normalize,
            divide_bin_width=divide_bin_width
        )

        self.finalize()

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, ypad=ypad)

        if self.config['draw_legend']:
            if legend_order is None:
                legend_order = self.get_labeled_legend_domains()
            self.draw_legend(ax, targets=legend_order)

        if comparison_options is not None:
            components = comparison_options.pop('components')
            for options in components:
                self.draw_comparison_data(
                    ax_ratio,
                    **options
                )
            self.decorate_comparison_axis(ax, ax_ratio, **comparison_options)
            return ax, ax_ratio

        return ax
