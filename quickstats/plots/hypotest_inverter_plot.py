from typing import Optional, Union

import pandas as pd

from quickstats.plots import AbstractPlot

class HypoTestInverterPlot(AbstractPlot):
    """
    Plot the p-value scan of a hypothesis test inversion: the observed
    CLs, CLb and CLs+b curves against the scanned parameter, with the
    expected CLs median and its one- and two-sigma bands.

    The input is a ``ROOT.RooStats.HypoTestInverterResult`` — in the
    typical use case, a toy-based CLs scan over a signal strength. A
    horizontal line marks the CL threshold (0.05 by default), where the
    crossing of the observed CLs curve reads off the 95% CL upper limit.

    Examples
    --------
    Build a small toy scan by hand (in practice the result comes out of
    a hypothesis test inversion) and draw the full scan::

        import numpy as np
        import ROOT
        from quickstats.plots import HypoTestInverterPlot

        rng = np.random.default_rng(1)
        poi = ROOT.RooRealVar('mu', 'mu', 1.0)
        result = ROOT.RooStats.HypoTestInverterResult('scan', poi, 0.95)
        for mu in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            null = ROOT.RooStats.SamplingDistribution(
                'null', 'null',
                ROOT.std.vector('double')(rng.chisquare(1, 500) / mu))
            alt = ROOT.RooStats.SamplingDistribution(
                'alt', 'alt',
                ROOT.std.vector('double')(rng.chisquare(1, 500)))
            point = ROOT.RooStats.HypoTestResult(f'point_{mu}')
            point.SetBackgroundAsAlt(True)
            point.SetNullDistribution(null)
            point.SetAltDistribution(alt)
            point.SetTestStatisticData(1.5)
            # each scan point deletes its own distributions
            ROOT.SetOwnership(null, False)
            ROOT.SetOwnership(alt, False)
            result.Add(mu, point)

        HypoTestInverterPlot(result).draw()

    The observed CLs curve alone against the one-sigma expected band,
    with the threshold line moved to CLs = 0.1::

        plot = HypoTestInverterPlot(result,
                                    config={'cl_threshold': 0.1})
        plot.draw(nsig=1, draw_CLb=False, draw_CLsplusb=False)

    Custom curve colors and labels, with the expected median restyled
    on its own::

        HypoTestInverterPlot(
            result,
            color_map={'CLs': 'black', '2sigma': 'gold'},
            label_map={'expected': 'Median expected CLs'},
            styles={'expected.errorbar': {'linestyle': ':'}},
        ).draw()
    """

    STYLES = {
        'axis':{
            'tick_bothsides': False
        },
        # every line target (CLs, CLb, CLs+b and the expected median) is an
        # errorbar; the base entry sets the shared width/markers so all line
        # artists match by default, and per-target '<target>.errorbar' entries
        # carry only the differences.
        'errorbar': {
            "linewidth": 1.75,
            "markersize": 5,
            "marker": 'o',
            "linestyle": '-',
        },
        # the expected median is a smooth dashed curve with no data markers
        'expected.errorbar': {
            "marker": 'None',
            "linestyle": '--',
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
        'legend': {
            'loc': 'upper right',
            'frameon': False
        },
        # the horizontal line marking the CL threshold (see the
        # 'cl_threshold' config entry for its position)
        'cl_line': {
            'color': 'r',
            'linestyle': '-',
            'linewidth': 1,
        },
    }

    # only the filled sigma bands are boxed in the legend; the line targets
    # (CLs, CLb, CLs+b, median) keep plain line handles (see remake_handles)
    CONFIG = {
        'polygon_legend_border': True,
        # the p-value at which the CL threshold line is drawn (draw_CL)
        'cl_threshold': 0.05,
    }

    # the standard gold / cyan expected bands, distinct colors for the three
    # observed curves, and a near-black expected median
    COLOR_MAP = {
        '2sigma': '#FDC536',
        '1sigma': '#4AD9D9',
        'expected': '#1A1A1A',
        'CLs': '#D62728',
        'CLb': '#9467BD',
        'CLsplusb': '#1F77B4',
    }

    LABEL_MAP = {
        '2sigma': r'Expected CLs $\pm 2\sigma$',
        '1sigma': r'Expected CLs $\pm 1\sigma$',
        'expected': 'Expected CLs Median',
        'CLs': 'Observed CLs',
        'CLb': 'Observed CLb',
        'CLsplusb': 'Observed CLs+b',
    }

    # the canonical legend order of the standard objects: the three observed
    # curves, then the expected median, then the sigma bands. Names not drawn
    # (nsig, draw_CLx, draw_observed) are dropped and any further labeled
    # artist (a user add_hline) trails; see AbstractPlot._default_legend_targets.
    LEGEND_ORDER = ('CLs', 'CLb', 'CLsplusb', 'expected', '1sigma', '2sigma')

    def __init__(self, result,
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict[str, str]]=None,
                 styles:Optional[Union[dict, str]]=None,
                 config:Optional[dict]=None,
                 styles_map:Optional[dict]=None,
                 template:Optional[Union[dict, str]]=None,
                 figure_index:Optional[int]=None,
                 verbosity:Union[int, str]='INFO'):
        """
        Parameters
        ----------
        result : ROOT.RooStats.HypoTestInverterResult
            The hypothesis test inversion result to plot.
        color_map : dict, optional
            Overrides for the standard colors, keyed by '2sigma', '1sigma',
            'expected', 'CLs', 'CLb' and 'CLsplusb'.
        label_map : dict, optional
            Overrides for the standard legend labels, keyed by '2sigma',
            '1sigma', 'expected', 'CLs', 'CLb' and 'CLsplusb'.
        styles : dict or str, optional
            Global styles for plot elements.
        config : dict, optional
            Plot configuration overrides. See
            :attr:`HypoTestInverterPlot.CONFIG`.
        styles_map : dict, optional
            Per-domain style overrides, merged over `styles`.
        template : dict or str, optional
            Template configuration merged beneath the explicit options: the
            name of a class template (see :attr:`TEMPLATES`), the path to a
            configuration file (JSON, YAML or TOML), or a dict of override
            fragments (``styles``, ``styles_map``, ``color_map``,
            ``label_map``, ``config``).
        figure_index : int, optional
            Index of the matplotlib figure to draw on.
        verbosity : int or str, default 'INFO'
            Logging verbosity.
        """
        self.result = result

        super().__init__(color_map=color_map,
                         label_map=label_map,
                         styles=styles,
                         config=config,
                         styles_map=styles_map,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)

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
        if not data:
            # no scan point carries an expected p-value distribution (e.g. a
            # result computed without stored toys), so there are no expected
            # bands or median to draw
            self.stdout.warning(
                'No expected p-value distribution found in the result; '
                'skipping the expected CLs bands and median.'
            )
            return
        df = pd.DataFrame(data).transpose().sort_index()
        mu_values = df.index.values
        n2sigma = df[-2].values
        n1sigma = df[-1].values
        median  = df[0].values
        p1sigma = df[1].values
        p2sigma = df[2].values

        handles = {}
        # resolving against the band target runs the domain cascade
        # ('2sigma.fill_between' styles keys) and overlays the band's mapped
        # facecolor and label
        if nsig >= 2:
            band_styles = self.get_target_styles('fill_between', '2sigma')
            handles['2sigma'] = ax.fill_between(mu_values, n2sigma, p2sigma, **band_styles)
        if nsig >= 1:
            band_styles = self.get_target_styles('fill_between', '1sigma')
            handles['1sigma'] = ax.fill_between(mu_values, n1sigma, p1sigma, **band_styles)
        # the expected median is a line target like the observed curves: draw
        # it as an errorbar without errors so all line artists share the
        # errorbar styling, and let its legend handle stay a plain line
        median_styles = self.get_target_styles('errorbar', 'expected')
        handles['expected'] = ax.errorbar(mu_values, median, **median_styles)
        # drawn in z-order (2 sigma behind 1 sigma behind the median); the
        # legend order is set by the class LEGEND_ORDER, not this registration
        self.update_legend_handles(handles)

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
        handles = {}
        if draw_CLs:
            curve_styles = self.get_target_styles('errorbar', 'CLs')
            handles['CLs'] = ax.errorbar(mu_values, CLs, yerr=CLsError, **curve_styles)
        if draw_CLb:
            curve_styles = self.get_target_styles('errorbar', 'CLb')
            handles['CLb'] = ax.errorbar(mu_values, CLb, yerr=CLbError, **curve_styles)
        if draw_CLsplusb:
            curve_styles = self.get_target_styles('errorbar', 'CLsplusb')
            handles['CLsplusb'] = ax.errorbar(mu_values, CLsplusb, yerr=CLsplusbError, **curve_styles)
        self.update_legend_handles(handles)

    def draw(self, nsig:int=2, draw_CLs:bool=True,
             draw_CLb:bool=True, draw_CLsplusb:bool=True,
             ymax:float=0.55, draw_CL:bool=True,
             draw_observed:bool=True, legend_order:Optional[list]=None,
             xlabel:str=r'$\mu$', ylabel:str='p value',
             xmin:Optional[float]=None, xmax:Optional[float]=None,
             ymin:float=-0.01):
        r"""
        Parameters
        ----------
        nsig : int, default 2
            Number of expected sigma bands to draw (0 to 2).
        draw_CLs, draw_CLb, draw_CLsplusb : bool, default True
            Whether to draw the corresponding observed curve.
        ymax : float, default 0.55
            Upper y-axis limit.
        draw_CL : bool, default True
            Whether to draw the CL threshold line (at the p-value given by
            the ``'cl_threshold'`` config entry, styled by the ``'cl_line'``
            styles entry).
        draw_observed : bool, default True
            Whether to draw the observed curves.
        legend_order : list, optional
            Custom order for legend entries.
        xlabel : str, default ``'$\mu$'``
            X-axis label.
        ylabel : str, default 'p value'
            Y-axis label.
        xmin, xmax : float, optional
            X-axis limits; when None, the scanned mu range is used.
        ymin : float, default -0.01
            Lower y-axis limit.
        """
        if nsig < 0 or nsig > 2:
            raise ValueError("nsig must be between 0 and 2")

        ax = self.draw_frame()

        self.draw_expected(ax, nsig=nsig)
        if draw_observed:
            self.draw_observed(ax, draw_CLs=draw_CLs, draw_CLb=draw_CLb,
                               draw_CLsplusb=draw_CLsplusb)
        n_entries = self.result.ArraySize()
        mu_list = []
        for i in range(n_entries):
            mu_list.append(self.result.GetXValue(i))
        if xmin is None:
            xmin = min(mu_list)
        if xmax is None:
            xmax = max(mu_list)
        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel,
                                  xlim=(xmin, xmax), ylim=(ymin, ymax))

        if draw_CL:
            line_styles = self.get_target_styles('cl_line')
            ax.axhline(self.config['cl_threshold'], **line_styles)

        # render any framework-registered artists (add_hline, ...) before the
        # legend, so their handles reach it
        self.finalize()
        # the default order is the class LEGEND_ORDER (further artists trail);
        # a caller's legend_order overrides it
        if legend_order is not None:
            self.legend_order = list(legend_order)
        # only the filled sigma bands are boxed in the legend, done centrally by
        # draw_legend via the polygon_legend_border config; the line targets keep
        # plain line handles
        self.draw_legend(ax)
        return ax
