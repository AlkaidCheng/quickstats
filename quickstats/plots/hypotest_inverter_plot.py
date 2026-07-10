from typing import Optional, Union

import matplotlib.patches as patches
import pandas as pd

from quickstats.plots import AbstractPlot
from quickstats.utils.common_utils import combine_dict

class HypoTestInverterPlot(AbstractPlot):

    STYLES = {
        'axis':{
            'tick_bothsides': False
        },
        'errorbar': {
            "linewidth": 1,
            "markersize": 5,
            "marker": 'o',
            "linestyle": '-',
        },
        # the CLs+b observed curve is drawn dotted
        'CLsplusb.errorbar': {
            "linestyle": 'dotted',
        },
        # alpha None pins the artist to the band color's own alpha (the
        # template default of 0.5 would make the bands translucent)
        'fill_between': {
            'alpha': None
        },
        'plot': {
            'color': 'k',
            'linestyle': '--',
            'linewidth': 1.5
        },
        'legend': {
            'loc': 'upper right',
            'frameon': False
        }
    }

    COLOR_PALLETE = {
        '2sigma': '#FDC536',
        '1sigma': '#4AD9D9',
        'CLs': 'r',
        'CLb': 'k',
        'CLsplusb': 'b'
    }

    LABEL_MAP = {
        '2sigma': r'Expected CLs $\pm 2\sigma$',
        '1sigma': r'Expected CLs $\pm 1\sigma$',
        'expected': 'Expected CLs Median',
        'CLs': 'Observed CLs',
        'CLb': 'Observed CLb',
        'CLsplusb': 'Observed CLs+b'
    }

    def __init__(self, result,
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict[str, str]]=None,
                 styles:Optional[Union[dict, str]]=None,
                 analysis_label_options:Optional[dict]=None):
        """
        Parameters
        ----------
        result : ROOT.RooStats.HypoTestInverterResult
            The hypothesis test inversion result to plot.
        color_map : dict, optional
            Overrides for the standard colors, keyed by '2sigma', '1sigma',
            'CLs', 'CLb' and 'CLsplusb'.
        label_map : dict, optional
            Overrides for the standard legend labels, keyed by '2sigma',
            '1sigma', 'expected', 'CLs', 'CLb' and 'CLsplusb'.
        styles : dict or str, optional
            Global styles for plot elements.
        analysis_label_options : dict, optional
            Options for analysis-label rendering.
        """
        self.result = result

        super().__init__(color_map=color_map,
                         label_map=label_map,
                         styles=styles,
                         analysis_label_options=analysis_label_options)

        self.color_pallete = combine_dict(self.COLOR_PALLETE, color_map)

    def get_expected_CLs_data(self):
        from quickstats.utils.roostats_utils import get_array_quantiles
        n_entries = self.result.ArraySize()
        data = {}
        for i in range(n_entries):
            s = self.result.GetExpectedPValueDist(i)
            if not s:
                continue
            values = s.GetSamplingDistribution().data()
            mu = self.result.GetXValue(i)
            data[mu] = get_array_quantiles(values)
        return data

    def draw_expected(self, ax, nsig:int=2):
        data = self.get_expected_CLs_data()
        df = pd.DataFrame(data).transpose().sort_index()
        mu_values = df.index.values
        n2sigma = df[-2].values
        n1sigma = df[-1].values
        median  = df[0].values
        p1sigma = df[1].values
        p2sigma = df[2].values

        if nsig >= 2:
            band_styles = self.get_target_styles('fill_between')
            band_styles['facecolor'] = self.color_pallete['2sigma']
            band_styles['label'] = self.get_target_label('2sigma')
            ax.fill_between(mu_values, n2sigma, p2sigma, **band_styles)
        if nsig >= 1:
            band_styles = self.get_target_styles('fill_between')
            band_styles['facecolor'] = self.color_pallete['1sigma']
            band_styles['label'] = self.get_target_label('1sigma')
            ax.fill_between(mu_values, n1sigma, p1sigma, **band_styles)
        line_styles = self.get_target_styles('plot')
        line_styles['label'] = self.get_target_label('expected')
        ax.plot(mu_values, median, **line_styles)

    def get_observed_CL_data(self):
        n_entries = self.result.ArraySize()
        data = {}
        for i in range(n_entries):
            mu = self.result.GetXValue(i)
            data[mu] = {
                'CLs'          : self.result.CLs(i),
                'CLb'          : self.result.CLb(i),
                'CLsplusb'     : self.result.CLsplusb(i),
                'CLsError'     : self.result.CLsError(i),
                'CLbError'     : self.result.CLbError(i),
                'CLsplusbError': self.result.CLsplusbError(i),
            }
        return data

    def draw_observed(self, ax, draw_CLs:bool=True, draw_CLb:bool=True,
                      draw_CLsplusb:bool=True):
        data = self.get_observed_CL_data()
        df = pd.DataFrame(data).transpose().sort_index()
        mu_values = df.index.values
        CLs = df['CLs'].values
        CLb = df['CLb'].values
        CLsplusb = df['CLsplusb'].values
        CLsError = df['CLsError'].values
        CLbError = df['CLbError'].values
        CLsplusbError = df['CLsplusbError'].values
        if draw_CLs:
            curve_styles = self.get_target_styles('errorbar', 'CLs')
            curve_styles['color'] = self.color_pallete['CLs']
            curve_styles['label'] = self.get_target_label('CLs')
            ax.errorbar(mu_values, CLs, yerr=CLsError, **curve_styles)
        if draw_CLb:
            curve_styles = self.get_target_styles('errorbar', 'CLb')
            curve_styles['color'] = self.color_pallete['CLb']
            curve_styles['label'] = self.get_target_label('CLb')
            ax.errorbar(mu_values, CLb, yerr=CLbError, **curve_styles)
        if draw_CLsplusb:
            curve_styles = self.get_target_styles('errorbar', 'CLsplusb')
            curve_styles['color'] = self.color_pallete['CLsplusb']
            curve_styles['label'] = self.get_target_label('CLsplusb')
            ax.errorbar(mu_values, CLsplusb, yerr=CLsplusbError, **curve_styles)

    def draw(self, nsig:int=2, draw_CLs:bool=True,
             draw_CLb:bool=True, draw_CLsplusb:bool=True,
             ymax:float=0.55, draw_CL:bool=True,
             draw_observed:bool=True):
        if nsig < 0 or nsig > 2:
            raise ValueError("nsig must be between 0 and 2")

        ax = self.draw_frame()

        self.draw_expected(ax, nsig=nsig)
        if draw_observed:
            self.draw_observed(ax, draw_CLs=draw_CLs,
                               draw_CLb=draw_CLb,
                               draw_CLsplusb=draw_CLsplusb)
        ax.set_xlabel(r"$\mu$", **self.styles['xlabel'])
        ax.set_ylabel("p value", **self.styles['ylabel'])

        ax.set_ylim(-0.01, ymax)
        n_entries = self.result.ArraySize()
        mu_list = []
        for i in range(n_entries):
            mu_list.append(self.result.GetXValue(i))
        ax.set_xlim(min(mu_list), max(mu_list))

        if draw_CL:
            ax.axhline(y=0.05, color='r', linestyle='-', linewidth=1)
        # border for the legend
        border_styles = self.get_target_styles('legend_border')
        border_styles['facecolor'] = 'none'
        border_leg = patches.Rectangle((0, 0), 1, 1, **border_styles)
        # reorder legends
        handles, labels = ax.get_legend_handles_labels()
        if nsig == 0:
            handles = handles[1:] + [handles[0]]
            labels = labels[1:] + [labels[0]]
        elif nsig == 1:
            handles[1].set_linewidth(1.0)
            handles = handles[2:] + [handles[0], (handles[1], border_leg)]
            labels = labels[2:] + [labels[0], labels[1]]
        elif nsig == 2:
            handles[1].set_linewidth(1.0)
            handles[2].set_linewidth(1.0)
            handles = handles[3:] + [handles[0], handles[1], (handles[2], border_leg)]
            labels = labels[3:] + [labels[0], labels[1], labels[2]]
        self.draw_legend(ax, handles, labels)
        return ax
