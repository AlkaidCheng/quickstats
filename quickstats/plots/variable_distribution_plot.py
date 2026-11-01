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
from quickstats.concepts import Histogram1D, StackedHistogram
from .core import PlotFormat, ErrorDisplayFormat
from .colors import ColorType, ColormapType
from .artists import get_artist_color_keys, inherit_style_colors
from .histogram_plot import HistogramPlot
from .comparison_options import DistributionComparisonComponent, DistributionComparisonOptions
from quickstats.plots.core import as_dataframe

T = TypeVar('T')

def _merge_styles(
    styles_map: dict[str, dict[str, Any]],
    primary_key: Optional[str] = None,
    use_sequence_options: bool = True,
    required_options: tuple[str, ...] = ('color', 'label'),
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
    required_options : tuple of str, optional
        The sequence options every target must set; a target without one
        raises. A sequence option not listed here may be unset for a
        target, which leaves None in its place in the list.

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
            if option in required_options and None in merged_styles[option]:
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
    Show how a variable is distributed across one or more samples —
    in the typical use case, a kinematic variable across the signal
    and background samples of an analysis.

    Each sample can be drawn on its own, pooled with others into a
    named group, or stacked with them. Counts can be weighted per
    event and normalized, errors can be drawn on any of the samples,
    and a panel below the main plot can show how one sample compares
    with another.

    Examples
    --------
    Two weighted samples, histogrammed and normalized to unit area::

        import numpy as np
        import pandas as pd
        from quickstats.plots import VariableDistributionPlot

        rng = np.random.default_rng(0)
        data = {
            'ggF': pd.DataFrame({
                'jet_pt': rng.exponential(60.0, 1000),
                'weight': rng.uniform(0.5, 1.5, 1000)}),
            'VBF': pd.DataFrame({
                'jet_pt': rng.exponential(90.0, 1000),
                'weight': rng.uniform(0.5, 1.5, 1000)}),
        }
        plot = VariableDistributionPlot(data)
        plot.draw('jet_pt', weight_name='weight',
                  xlabel='Leading jet $p_T$', unit='GeV')

    The production modes pooled into one signal group, recolored and
    restyled through the group's own key::

        plot = VariableDistributionPlot(
            data,
            plot_options={'Signal': {'samples': ['ggF', 'VBF']}},
            color_map={'Signal': 'crimson'},
            styles={'Signal.hist': {'linestyle': '--'}})
        plot.draw('jet_pt', weight_name='weight')

    The samples stacked, with one error band covering the whole
    stack::

        plot = VariableDistributionPlot(
            data,
            config={'combine_stacked_error': True},
            label_map={'stacked_1.error': 'Stat. uncertainty'})
        plot.draw('jet_pt', weight_name='weight', stacked=True)

    Parameters
    ----------
    data : pandas.DataFrame or dict of pandas.DataFrame
        The input data: one dataframe, or a dictionary of dataframes
        keyed by sample name. A name may not contain ``.`` or ``*`` or
        be one of the class's reserved words (``error``, ``masked`` or
        ``comparison``).
    plot_options : dict, optional
        Per-sample or per-group drawing options. A key naming a
        loaded sample configures that sample alone; any other key
        defines a new group pooling the samples it lists. A group
        name may use any characters except ``.`` and ``*``; display
        text with those characters belongs in `label_map`. Each entry
        may carry:

        - ``samples``: the sample names pooled into the group
          (default: the key itself).
        - ``weight_scale``: a factor scaling the group's weights.
        - ``styles``: options of the drawing call (``ax.hist`` for
          the ``'hist'`` format, ``ax.errorbar`` for ``'errorbar'``),
          layered over the group's resolved styles.
        - ``error_styles``: options of the error decoration
          (``ax.errorbar``, ``ax.fill_between`` or ``ax.bar`` for the
          ``'errorbar'``, ``'fill'`` and ``'shade'`` formats). When
          both formats are ``'errorbar'``, the error draws with
          ``styles`` instead.
        - ``plot_format``: ``'hist'`` or ``'errorbar'``; defaults to
          the ``plot_format`` config option.
        - ``error_format``: ``'errorbar'``, ``'fill'`` or
          ``'shade'``; defaults to ``'errorbar'`` for an errorbar
          draw and to the ``error_format`` config option otherwise.
        - ``show_error``: whether to draw the error decoration.
        - ``primary``: marks the group whose formats and styles
          govern the stack it belongs to.
        - ``stack_index``: groups sharing an index stack together
          when drawn with ``stacked=True`` (default 1, one common
          stack).
        - ``mask_condition``: the bins to hide, given as a
          ``(start, end)`` range or as a function of the bin centers
          and contents returning True for each bin to hide. With an
          ``errorbar`` plot format the hidden bins draw separately in
          the ``masked.errorbar`` styles, or are left out without such
          an entry; with a histogram format they are simply not drawn
          (as bins of zero content), and no masked styles apply.
    color_map : dict, optional
        Color overrides by sample or group name. An unmapped name
        takes the next color of `color_cycle`. The members of a stack
        are colored one by one, each by its own entry. An entry for the
        stack itself (``'stacked_1'``, the ``stacked_object_id`` config
        option) colors the stack's own artists: its combined error band
        (the ``combine_stacked_error`` config option), which otherwise
        takes the color of the primary member or else of the first
        member, and the masked parts of its members, which otherwise
        draw in their members' colors. A ``'stacked_1.masked'`` entry
        colors the masked parts alone.
    color_cycle : ColormapType, optional
        The color sequence for samples without a `color_map` entry.
    label_map : dict, optional
        Legend-label overrides by sample or group name. A
        ``'<name>.error'`` entry labels a separate error entry (see
        the ``isolate_error_legend`` config option) and a
        ``'<name>.masked'`` entry the masked part of a histogram.
        The members of a stack are legend entries of their own,
        labeled as when drawn separately: a ``'<stack>.<name>'``
        entry (``'stacked_1.ggF'``, see the ``stacked_object_id``
        config option) relabels a sample or group in that stack
        alone. The stack's own entry fills the masked template of
        its members' masked parts.
    styles : dict or str, optional
        Style overrides. Step histograms take the ``hist`` entry,
        point draws ``errorbar``, and the filled / shaded error
        decorations ``fill_between`` / ``bar``; a key scoped to one
        sample or group (``'ggF.hist'``) styles that one alone, and
        one scoped to a stack (``'stacked_1.hist'``) styles every
        member of the stack, except for a color, which the members
        take one by one (see `color_map`). The masked part of a masked
        histogram drawn as points takes the ``masked.errorbar`` entry,
        or ``'ggF.masked.errorbar'`` for one sample, layered over the
        sample's own point styles; without one the masked bins are
        left out.
    styles_map : dict, optional
        Per-sample style overrides, merged over `styles`.
    config : dict, optional
        Configuration overrides:

        - ``plot_format`` (default ``'hist'``) and ``error_format``
          (default ``'shade'``): how a group and its errors draw when
          its `plot_options` entry does not choose (see there for the
          allowed formats).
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
          no color of its own takes the drawn color of its group. A
          member of a stack reads the option from its own entry
          (``'stacked_1.ggF'`` or its bare name), else from the
          stack's (``'stacked_1'``).
        - ``combine_stacked_error`` (default False): draw one error
          decoration covering a whole stack instead of one per
          member.
        - ``isolate_error_legend`` (default False): give each error
          decoration its own legend entry, labeled by the
          ``'<name>.error'`` entry of `label_map`.
        - ``polygon_legend_handle`` (default ``'line'``): the legend
          handle drawn for a histogram — ``'line'`` draws the handle
          of an outline-only (step) histogram as a line matching its
          outline, ``'box'`` keeps the filled box.
        - ``stacked_object_id`` (default ``'stacked_{index}'``): the
          name of each drawn stack of more than one group,
          ``'stacked_1'`` for the default index. A stack's styles
          and its members' legend labels (``'stacked_1.ggF'``) are
          addressed by that name, and so are its combined error
          band (``'stacked_1.error'``) and the masked parts of its
          members, which draw in the ``'stacked_1.masked.errorbar'``
          entry under the ``'stacked_1.masked'`` label.
        - ``default_ylabel``: the y-axis labels used when
          :meth:`draw` is given no ``ylabel``, one per normalization
          state; the ``{bin_width}``, ``{unit}`` and ``{space}``
          fields fill from the binning and the ``unit`` draw option.
    config_map : dict, optional
        Per-sample or per-group configuration overrides. The
        ``'comparison'`` entry sets the defaults of the comparison
        panel, which otherwise draws as points with error bars.
    template : str or dict, optional
        A template configuration applied under the other options.
    figure_index : int, optional
        Index of the matplotlib figure to draw on.
    verbosity : int or str, default 'INFO'
        Logging verbosity.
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
            options.setdefault('stack_index', 1)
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
            if self.get_target_config('isolate_error_legend', target):
                error_target = self.label_map.join(target, 'error')
                error_styles.setdefault(
                    'label', self.get_target_label('error', target) or error_target)
            else:
                # the error decoration shares the target's legend entry, whose
                # text is read from whichever of the two is drawn first, so it
                # carries the target's own label
                error_styles['label'] = styles.get('label')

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
                options['masked_styles'] = self.resolve_masked_styles(
                    options['plot_format'], target, label=options['styles'].get('label'))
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
            plot_artist = options['plot_format'].artist
            stack_styles = self.get_target_styles(plot_artist, target, merge=False)
            if len(components) > 1:
                # the members draw one colour each, so a colour addressed to
                # the stack cannot colour them: it colours the stack's own
                # artists, its combined error band and its masked parts
                for key in get_artist_color_keys(plot_artist):
                    stack_styles.pop(key, None)
            styles = mp.concat((styles, stack_styles))
            if len(components) > 1:
                # the members are the legend entries, each labeled under the
                # stack's domain; a label set in a member's own drawing
                # options takes priority, as in a separate draw
                member_labels = self.get_stack_member_labels(target, targets_group)
                styles['label'] = [
                    (plot_options.get(t, {}).get('styles') or {}).get('label') or member_label
                    for t, member_label in zip(targets_group, member_labels)
                ]
                # the stack's own label fills the template of its masked part
                label = self.get_target_label(target) or target
            else:
                label = styles.get('label')
            if len(components) > 1:
                inherit_colors = self.get_stack_member_config(
                    'inherit_color', target, targets_group)
            else:
                inherit_colors = [
                    self.get_target_config('inherit_color', t) for t in targets_group]
            error_styles_map = {}
            for t, inherit_color in zip(targets_group, inherit_colors):
                member_error = components[t].pop('error_styles')
                # a member's plot color is fixed here, so its error takes it
                # here when the member inherits; otherwise it keeps no color
                if inherit_color:
                    member_error.setdefault('color', styles_map[t].get('color'))
                error_styles_map[t] = member_error
            use_sequence_options &= not combine_stacked_error
            error_styles = _merge_styles(
                error_styles_map, primary_target,
                use_sequence_options=use_sequence_options,
                required_options=('label',),
            )
            error_artist = options['error_format'].artist
            stack_error_styles = self.get_target_styles(error_artist, target, merge=False)
            # an errorbar draw shows its errors per member whatever the config
            combined_error = (
                combine_stacked_error and options['plot_format'] != PlotFormat.ERRORBAR)
            if len(components) > 1 and not combined_error:
                # one error decoration per member, coloured after its member
                for key in get_artist_color_keys(error_artist):
                    stack_error_styles.pop(key, None)
            error_styles = mp.concat((error_styles, stack_error_styles))
            if combine_stacked_error:
                # one band covers the whole stack, so it belongs to the stack
                # rather than to any target within it and is named by the stack
                # (config['stacked_object_id'])
                error_styles['label'] = (
                    self.get_target_label('error', target)
                    or self.label_map.join(target, 'error')
                )
            elif len(components) > 1 and not self.get_target_config('isolate_error_legend', target):
                # each member's error decoration shares that member's legend
                # entry, labeled under the stack above
                error_styles['label'] = list(styles['label'])
            # the masked parts of a stack draw in one styles entry and share
            # one legend entry, so like the combined error band they belong
            # to the stack and are named by it
            masked_styles = self.resolve_masked_styles(
                options['plot_format'], target, label=label)
            if len(components) > 1 and masked_styles is not None:
                # the stack's mapped colour reaches the masked parts that
                # name no colour of their own; without one they draw in the
                # colours of their members
                stack_color = self.get_target_color(target)
                if stack_color is not None:
                    inherit_style_colors(masked_styles, {'color': stack_color})
            options.update({
                'styles': styles,
                'error_styles': error_styles,
                'masked_styles': masked_styles,
            })
            final_plot_options[target] = options
        return final_plot_options

    def _resolved_target_color(
        self,
        plot_options: dict[str, dict[str, Any]],
        target: str,
        key: str,
    ) -> Optional[ColorType]:
        """The color the resolved `plot_options` give the plot (`key`
        ``'styles'``) or error (`key` ``'error_styles'``) artist of
        `target`; a stack member's is its entry in the stack's color list,
        and a list that belongs to a stack as a whole is no target's."""
        if target in plot_options:
            color = plot_options[target][key].get('color')
        else:
            stack = next((options for options in plot_options.values()
                          if target in options['components']), None)
            if stack is None:
                return None
            color = stack[key].get('color')
            if is_indexable_sequence(color):
                color = color[list(stack['components']).index(target)]
        return None if is_indexable_sequence(color) else color

    def _comparison_styles(
        self,
        component: DistributionComparisonComponent,
        plot_options: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The styles and error styles a comparison component is drawn
        with: its own, taking the target's resolved plot and error colors
        where they name none and ``inherit_color`` is set."""
        styles = dict(component.styles or {})
        error_styles = dict(component.error_styles or {})
        if self.get_target_config('inherit_color'):
            for options, key in ((styles, 'styles'), (error_styles, 'error_styles')):
                color = self._resolved_target_color(plot_options, component.target, key)
                if color is not None:
                    options.setdefault('color', color)
        return styles, error_styles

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
        title: Optional[str] = None,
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
        comparison_options: Optional[Union[DistributionComparisonOptions, dict[str, Any], list[dict[str, Any]]]] = None,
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
            Filter the data with the given selection (a boolean
            expression), applied before any variable scaling. By
            default None.
        xlabel : str, optional
            Label of x-axis, by default None (no label).
        ylabel : str, optional
            Label of y-axis; defaults to the configured ``default_ylabel``
            template ('Fraction of Events / {bin_width:.2g}{space}{unit}'
            when normalized).
        title : str, optional
            Title of the plot, drawn with the ``title`` styles entry.
        unit : str, optional
            Unit of the variable, by default None.
        bins : Union[int, Sequence], optional
            Number of bins or bin edges, by default 25.
        bin_range : Sequence, optional
            Range of histogram bins, by default None.
        clip_weight : bool
            If True, ignore data outside the bin range when evaluating
            the total weight used in normalization, by default True.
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
        comparison_options : DistributionComparisonOptions, dict or list of dict, optional
            The comparison panel, a :class:`~quickstats.plots.DistributionComparisonOptions`
            or a dict with its keys::

                {'components': [{'reference': 'mc', 'target': 'data'}]}

            The names are samples or sample groups, and a component
            always draws as error bars. The options and their defaults
            are those of :class:`~quickstats.plots.DistributionComparisonOptions` and
            :class:`~quickstats.plots.DistributionComparisonComponent`; an unknown
            key is refused. The panel is documented with examples in
            :doc:`/plotting/comparison-options`.
        legend_order : List[str], optional
            Order of legend labels, by default None.

        Returns
        -------
        Axes or Tuple[Axes, Axes]
            The main axes, or the (main, comparison) axes when a
            comparison panel is drawn.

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
        if comparison_options is not None:
            comparison_options = DistributionComparisonOptions.parse(
                comparison_options, defaults=self.get_comparison_defaults())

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

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel, title=title)
        self.set_axis_range(ax, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, ypad=ypad)

        if self.config['draw_legend']:
            if legend_order is None:
                legend_order = self.get_labeled_legend_domains()
            self.draw_legend(ax, targets=legend_order)

        if comparison_options is not None:
            for component in comparison_options.components:
                plot_format = comparison_options.resolve(component, 'plot_format')
                if plot_format != PlotFormat.ERRORBAR:
                    raise ValueError(
                        f"a comparison component of {type(self).__name__} is drawn as "
                        f"error bars: plot_format must be 'errorbar', got {plot_format.name.lower()!r}")
                styles, error_styles = self._comparison_styles(component, plot_options)
                self.draw_comparison_data(
                    ax_ratio,
                    reference=component.reference,
                    target=component.target,
                    mode=comparison_options.resolve(component, 'mode'),
                    plot_format=plot_format,
                    error_format=comparison_options.resolve(component, 'error_format'),
                    styles=styles,
                    error_styles=error_styles,
                    show_error=component.show_error,
                )
            self.decorate_comparison_axis(
                ax, ax_ratio, mode=comparison_options.mode, ylabel=comparison_options.ylabel,
                ylim=comparison_options.ylim, ypad=comparison_options.ypad,
                reference_value=self.get_comparison_reference_value(comparison_options))
            return ax, ax_ratio

        return ax
