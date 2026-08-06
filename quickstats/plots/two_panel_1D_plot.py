from typing import Optional, Union
import pandas as pd

from quickstats.plots import get_color_cycle, get_cmap

from quickstats.plots import General1DPlot

class TwoPanel1DPlot(General1DPlot):

    STYLES = {
        'fill_between': {
             'alpha': 0.3,
             'hatch': None,
             'linewidth': 1.0
        },
        'ratio_frame':{
            'height_ratios': (1, 1),
            'hspace': 0.05
        },
        'legend_lower': {
        }
    }

    CONFIG: dict[str, bool] = {
        'error_format': 'fill',
        'isolate_error_legend': False,
        'inherit_color': True,
        'error_on_top': True
    }

    def __init__(
        self,
        data_map:Union[pd.DataFrame, dict[str, pd.DataFrame]],
        label_map:Optional[dict]=None,
        styles_map:Optional[dict]=None,
        color_cycle=None,
        color_cycle_lower=None,
        styles:Optional[Union[dict, str]]=None,
        analysis_label_options:Optional[dict]=None,
        config:Optional[dict]=None
    ):

        super().__init__(
            data_map=data_map,
            color_cycle=color_cycle,
            label_map=label_map,
            styles_map=styles_map,
            styles=styles,
            analysis_label_options=analysis_label_options,
            config=config
        )
        if color_cycle_lower is not None:
            self.cmap_lower = get_cmap(color_cycle_lower)
        else:
            self.cmap_lower = None

    def draw(
        self,
        xattrib:str,
        yattrib_upper:str,
        yattrib_lower:str,
        targets_upper:Optional[list[str]]=None,
        targets_lower:Optional[list[str]]=None,
        yerrloattrib_upper:Optional[str]=None,
        yerrhiattrib_upper:Optional[str]=None,
        yerrloattrib_lower:Optional[str]=None,
        yerrhiattrib_lower:Optional[str]=None,
        offset_error: bool = False,
        xlabel:Optional[str]=None,
        xmin:Optional[float]=None,
        xmax:Optional[float]=None,
        ylabel_upper:Optional[str]=None,
        ylabel_lower:Optional[str]=None,
        ymin_lower:Optional[float]=None,
        ymin_upper:Optional[float]=None,
        ymax_lower:Optional[float]=None,
        ymax_upper:Optional[float]=None,
        ypad_upper:Optional[float]=0.3,
        ypad_lower:Optional[float]=0.3,
        title: Optional[str] = None,
        logx:bool=False,
        logy_upper:bool=False,
        logy_lower:bool=False,
        legend_order_upper: Optional[list[str]] = None,
        legend_order_lower: Optional[list[str]] = None
    ):
        """Draw two vertically stacked panels sharing the x-axis.

        Parameters
        ----------
        xattrib : str
            Column name for the x values (shared by both panels).
        yattrib_upper, yattrib_lower : str
            Column name for each panel's y values.
        targets_upper, targets_lower : Optional[list[str]]
            Targets to draw in each panel.
        yerrloattrib_upper, yerrhiattrib_upper : Optional[str], default None
            Columns for the upper panel's lower/upper y errors.
        yerrloattrib_lower, yerrhiattrib_lower : Optional[str], default None
            Columns for the lower panel's lower/upper y errors.
        offset_error : bool, default False
            Interpret the error columns as offsets from the nominal
            values; by default they are absolute (lo, hi) positions.
        xlabel : Optional[str], default None
            X-axis label (drawn under the lower panel).
        xmin, xmax : Optional[float], default None
            X-axis range.
        ylabel_upper, ylabel_lower : Optional[str], default None
            Per-panel y-axis labels.
        ymin_upper, ymax_upper, ymin_lower, ymax_lower : Optional[float], default None
            Per-panel y-axis ranges.
        ypad_upper, ypad_lower : Optional[float], default 0.3
            Per-panel y-axis padding fractions.
        title : Optional[str], default None
            Plot title.
        logx : bool, default False
            Use a logarithmic x-axis.
        logy_upper, logy_lower : bool, default False
            Per-panel logarithmic y-axis.
        legend_order_upper, legend_order_lower : Optional[list[str]], default None
            Per-panel legend entry order.

        Returns
        -------
        (Axes, Axes)
            The upper and lower axes.
        """
        self.reset_metadata()

        if self.cmap_lower is not None:
            prop_cycle_lower = get_color_cycle(self.cmap_lower)
        else:
            prop_cycle_lower = None
        ax_upper, ax_lower = self.draw_frame(
            logx=logx,
            logy=logy_upper,
            logy_lower=logy_lower,
            prop_cycle_lower=prop_cycle_lower,
            frametype='ratio'
        )

        for (domain, ax, targets, yattrib,
             yerrloattrib, yerrhiattrib) in [
            ('upper', ax_upper, targets_upper, yattrib_upper, yerrloattrib_upper, yerrhiattrib_upper),
            ('lower', ax_lower, targets_lower, yattrib_lower, yerrloattrib_lower, yerrhiattrib_lower)
        ]:
            for target in self.resolve_targets(targets):
                self.draw_single_target(
                    ax,
                    target=target,
                    xattrib=xattrib,
                    yattrib=yattrib,
                    yerrloattrib=yerrloattrib,
                    yerrhiattrib=yerrhiattrib,
                    offset_error=offset_error,
                    domain=domain
                )

        self.draw_axis_components(ax_upper, ylabel=ylabel_upper, title=title)
        ax_upper.tick_params(axis='x', labelbottom=False)
        self.draw_axis_components(ax_lower, xlabel=xlabel, ylabel=ylabel_lower)
        self.set_axis_range(ax_upper, xmin=xmin, xmax=xmax,
                            ymin=ymin_upper, ymax=ymax_upper, ypad=ypad_upper)
        self.set_axis_range(ax_lower, xmin=xmin, xmax=xmax,
                            ymin=ymin_lower, ymax=ymax_lower, ypad=ypad_lower)

        # render any framework-registered artists (add_hline, ...) on both panels
        self.finalize()

        if self.config['draw_legend']:
            def panel_order(order: Optional[list[str]], panel: str) -> Optional[list[str]]:
                # registry keys are panel-qualified; bare user names address
                # the entry within the panel
                if order is None:
                    return None
                return [name if name.startswith(f'{panel}.') else f'{panel}.{name}'
                        for name in order]
            self.draw_legend(
                ax_upper,
                targets=panel_order(legend_order_upper, 'upper'),
                **self.styles['legend']
            )
            self.draw_legend(
                ax_lower,
                targets=panel_order(legend_order_lower, 'lower'),
                **self.styles['legend_lower']
            )
        return ax_upper, ax_lower

