from typing import Optional, Union
import math

import numpy as np
from matplotlib.lines import Line2D

from quickstats.plots import AbstractPlot

class TestStatisticDistributionPlot(AbstractPlot):

    STYLES = {
        # legends sit inside the axes at the top right; in a comparison plot the
        # secondary legend stacks below the primary, both left-aligned (shared
        # left edge) via the domain-qualified entries below
        'legend': {
            'fontsize': 12,
            'ncol': 2
        },
        'primary.legend': {
            'loc': 'upper left',
            'bbox_to_anchor': (0.58, 0.99)
        },
        'secondary.legend': {
            'loc': 'upper left',
            'bbox_to_anchor': (0.58, 0.68)
        },
        # the statistics annotation sits in the right margin (outside the axes)
        # via the native ax.annotate 'xy' / 'xycoords' options; each dataset's
        # value box and comparison header carry their own axes-fraction 'xy',
        # resolved through the domain-qualified '<domain>.annotate' entries. The
        # secondary block stacks below the primary (same x) rather than beside it
        'annotate':{
            'fontsize': 12,
            'horizontalalignment': 'left',
            'verticalalignment': 'top',
            'xycoords': 'axes fraction',
            'bbox': {'facecolor': 'white', 'edgecolor': 'white', 'pad': 5, 'alpha': 0.8},
            'xy': (1.02, 0.94)
        },
        'secondary.annotate': {
            'xy': (1.02, 0.49)
        },
        'header.annotate': {
            'xy': (1.02, 1.0)
        },
        'secondary_header.annotate': {
            'xy': (1.02, 0.55)
        },
        'errorbar': {
            "zorder": 999
        },
        # quantile marker lines share their linestyle within a dataset; the
        # secondary dataset is dashed, which the legend's linestyle key explains
        'quantile': {
            'linestyle': '-'
        },
        'secondary.quantile': {
            'linestyle': '--'
        }
    }

    COLOR_MAP = {
        # test-statistic distributions: blue = f(q|mu), red = f(q|0); the
        # secondary (asimov) overlays use the lighter tint of the same hue
        'null': '#3B6FB6',
        'alt': '#C0392B',
        'secondary.null': '#9DC3E6',
        'secondary.alt': '#F1A9A0',
        # quantile marker lines
        'observed': '#1A1A1A',
        'expected': '#6C4AB6',
        '1sigma': '#43A047',
        '2sigma': '#E1A100',
        # neutral swatch for the linestyle key (solid vs dashed = dataset)
        'linestyle_key': '#333333'
    }

    LABEL_MAP = {
        # test-statistic distributions; placeholders: {teststat}, {annotate}
        'null': r'$f({teststat}|\mu)$ {annotate}',
        'alt': r'$f({teststat}|0)$ {annotate}',
        # asymptotic-approximation curves; placeholder: {teststat}
        'asymptotic.null': r'$f({teststat}|\mu)$ asymptotic',
        'asymptotic.alt': r'$f({teststat}|0)$ asymptotic',
        # quantile marker lines; placeholder: {teststat}
        'quantile.observed': r'${teststat}^{{obs}}$',
        'quantile.m2sigma': r'${teststat}^{{exp}}(-2\sigma)$',
        'quantile.m1sigma': r'${teststat}^{{exp}}(-1\sigma)$',
        'quantile.expected': r'${teststat}^{{exp}}$',
        'quantile.p1sigma': r'${teststat}^{{exp}}(+1\sigma)$',
        'quantile.p2sigma': r'${teststat}^{{exp}}(+2\sigma)$',
        # comparison-plot header annotations; placeholders: {teststat}, {annotate}
        'annotation': r'${teststat}$ {annotate}',
    }

    def __init__(self, result:"ROOT.RooStats.HypoTestResult",
                 sec_result:Optional["ROOT.RooStats.HypoTestResult"]=None,
                 teststat_str:str=r"\~{q}_{\mu}",
                 sec_teststat_str:str=r"\~{q}_{\mu}",
                 annotate_str:str=r"toys",
                 sec_annotate_str:str=r"toys",
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 analysis_label_options:Optional[Union[dict, str]]='default'):
        """
        Parameters
        ----------
        result : ROOT.RooStats.HypoTestResult
            The hypothesis test result to plot.
        sec_result : ROOT.RooStats.HypoTestResult, optional
            A secondary hypothesis test result overlaid for comparison.
        teststat_str, sec_teststat_str : str, optional
            LaTeX strings for the primary / secondary test statistic.
        annotate_str, sec_annotate_str : str, optional
            Annotation strings for the primary / secondary result.
        color_map : dict, optional
            Overrides for the standard colors, keyed by 'null', 'alt', the
            quantile-line keys 'observed', 'expected', '1sigma', '2sigma',
            and the secondary-result variants under the 'secondary' domain
            ('secondary.null', 'secondary.alt'). A key without a
            domain-scoped entry falls back to the standard color.
        label_map : dict, optional
            Overrides for the legend/annotation label templates. Each value is
            a ``str.format`` template resolved with two placeholders:
            ``{teststat}`` (the test-statistic LaTeX string) and ``{annotate}``
            (the annotation string). Recognised keys:

            - ``'null'`` / ``'alt'`` -- test-statistic distributions
              (``{teststat}``, ``{annotate}``);
            - ``'asymptotic.null'`` / ``'asymptotic.alt'`` -- asymptotic
              curves (``{teststat}``);
            - ``'quantile.observed'``, ``'quantile.expected'``,
              ``'quantile.m2sigma'``, ``'quantile.m1sigma'``,
              ``'quantile.p1sigma'``, ``'quantile.p2sigma'`` -- quantile
              marker lines (``{teststat}``);
            - ``'annotation'`` -- comparison-plot header labels
              (``{teststat}``, ``{annotate}``).

            Secondary-result labels are resolved under the ``'secondary'``
            domain (e.g. ``'secondary.null'``); a key without a domain-scoped
            entry falls back to the base key.
        styles : dict or str, optional
            Global styles for plot elements.
        analysis_label_options : dict or str, optional
            Options for analysis-label rendering.
        """
        super().__init__(color_map=color_map, label_map=label_map, styles=styles,
                         analysis_label_options=analysis_label_options)

        self.result = result
        from quickstats.utils.roostats_utils import get_hypotest_data
        self.data = get_hypotest_data(self.result)
        self.teststat_str = teststat_str
        self.annotate_str = annotate_str

        # secondary result (for comparison plot)
        self.sec_result = sec_result
        if self.sec_result is None:
            self.sec_data = None
        else:
            self.sec_data = get_hypotest_data(self.sec_result)
        self.sec_teststat_str = sec_teststat_str
        self.sec_annotate_str = sec_annotate_str

        self.asymptotic_mu = None
        self.asymptotic_sigma = None

    def draw_distribution(self, ax, data, weight, label:str,
                          color:Optional[str]=None,
                          nbins:int=75, xmax:float=40.):
        n, bins   = np.histogram(data, bins=nbins, range=(0, xmax),
                                 density=False, weights=weight/weight.sum())
        bin_centers  = 0.5*(bins[1:] + bins[:-1])
        bin_width    = bin_centers[1] - bin_centers[0]
        h = ax.errorbar(bin_centers, n, color=color, xerr=0.5*bin_width,
                        yerr = (n/weight.sum())**0.5, label=label,
                        **self.styles['errorbar'])
        return h

    @staticmethod
    def get_qmutilde_cdf(qmutilde, mu:float, muprime:float, sigma:float, scale_factor:float=1.):
        mu2 = mu * mu
        sigma2 = sigma * sigma
        mu2oversigma2 = mu2 / sigma2
        if (muprime != mu):
            if (qmutilde < mu2oversigma2):
                value = 0.5 * (1. / np.sqrt(2. * np.pi)) * (1. / np.sqrt(qmutilde)) * \
                        np.exp(-0.5 * np.power(np.sqrt(qmutilde) - (mu - muprime) / sigma, 2))
            else:
                value = 0.5 * sigma * (1. / mu) * (1. / np.sqrt(2. * np.pi)) * \
                        np.exp(-0.5 * np.power((qmutilde - (mu2 - 2 * mu * muprime) / (sigma2)) / (2. * mu / sigma), 2))
        else:
            if (qmutilde < mu2oversigma2):
                value = 0.5 * (1. / np.sqrt(2. * np.pi)) * (1. / np.sqrt(qmutilde)) * \
                        np.exp(-0.5 * qmutilde)
            else:
                value = 0.5 * sigma * (1. / mu) * (1. / np.sqrt(2. * np.pi)) * \
                        np.exp(-0.5 * np.power((qmutilde + mu2oversigma2) / (2. * mu / sigma), 2))
        value *= scale_factor
        return value

    def set_asymptotic_params(self, mu:Optional[float]=None, sigma:Optional[float]=None):
        self.asymptotic_mu    = mu
        self.asymptotic_sigma = sigma

    def draw_asymptotic(self, ax, xmax:float, nbins:int):
        if (self.asymptotic_mu is None) or (self.asymptotic_sigma is None):
            raise RuntimeError(" mu and sigma values for asymptotic results are not initialized")
        bins = np.linspace(0, xmax, nbins+1)
        bin_centers  = 0.5*(bins[1:] + bins[:-1])
        bin_width    = bin_centers[1] - bin_centers[0]
        mu = self.asymptotic_mu
        sigma = self.asymptotic_sigma
        asym_curve_null = np.array([self.get_qmutilde_cdf(i, mu, mu, sigma, bin_width) for i in bin_centers])
        asym_curve_alt  = np.array([self.get_qmutilde_cdf(i, mu, 0, sigma, bin_width) for i in bin_centers])
        h_asym_null = ax.plot(bin_centers, asym_curve_null,
                              color=self.get_target_color('null'),
                              label=self._resolve_label('null', teststat=self.teststat_str,
                                                        annotate=self.annotate_str,
                                                        target='asymptotic'))
        h_asym_alt  = ax.plot(bin_centers, asym_curve_alt,
                              color=self.get_target_color('alt'),
                              label=self._resolve_label('alt', teststat=self.teststat_str,
                                                        annotate=self.annotate_str,
                                                        target='asymptotic'))
        return h_asym_null, h_asym_alt

    def draw_annotation(self, ax, data, styles):
        null_converged = data['null']['size']
        alt_converged = data['alt']['size']
        obs_pmu = data['observed']['CLsplusb']
        obs_pmu_err = data['observed']['CLsplusbError']
        obs_pb = 1 - data['observed']['CLb']
        obs_pb_err = data['observed']['CLbError']
        obs_CLs = data['observed']['CLs']
        obs_CLs_err = data['observed']['CLsError']
        exp_pmu = data['expected']['CLsplusb']
        exp_pmu_err = data['expected']['CLsplusbError']
        exp_pb = 1 - data['expected']['CLb']
        exp_pb_err = data['expected']['CLbError']
        exp_CLs = data['expected']['CLs']
        exp_CLs_err = data['expected']['CLsError']
        ax.annotate('\n'.join([fr'     # converged null : {null_converged}',
                    fr'     # converged alt   : {alt_converged}',
                    fr'$p_{{\mu}}^{{obs}}$(toys)    = {obs_pmu:.4f} $\pm$ {obs_pmu_err:.4f}',
                    fr'$p_{{b}}^{{obs}}$(toys)    = {obs_pb:.4f} $\pm$ {obs_pb_err:.4f}',
                    fr'$CL_s^{{obs}}$(toys)  = {obs_CLs:.4f} $\pm$ {obs_CLs_err:.4f}',
                    fr'$p_{{\mu}}^{{exp}}$(toys)    = {exp_pmu:.4f} $\pm$ {exp_pmu_err:.4f}',
                    fr'$p_{{b}}^{{exp}}$(toys)    = {exp_pb:.4f} $\pm$ {exp_pb_err:.4f}',
                    fr'$CL_s^{{exp}}$(toys)  = {exp_CLs:.4f} $\pm$ {exp_CLs_err:.4f}']),
                    **styles)


    def draw_quantiles(self, ax, data, teststat_str:str=r"\~{q}_{\mu}",
                       domain:Optional[str]=None, ymax:float=0.7):
        linestyle = self.get_target_styles('quantile', domain)['linestyle']
        color = self._quantile_colors(domain)
        qmu_obs = data['observed']['teststat']
        qmu_exp = data['expected']['teststat'][0]
        qmu_exp_n2s = data['expected']['teststat'][-2]
        qmu_exp_n1s = data['expected']['teststat'][-1]
        qmu_exp_p1s = data['expected']['teststat'][1]
        qmu_exp_p2s = data['expected']['teststat'][2]
        h_obs = ax.axvline(qmu_obs, 0, ymax, color=color['observed'],
                           linestyle=linestyle,
                           label=self._resolve_label('observed', teststat=teststat_str,
                                                      target='quantile'))
        h_n2s = ax.axvline(qmu_exp_n2s, 0, ymax, color=color['2sigma'],
                           linestyle=linestyle,
                           label=self._resolve_label('m2sigma', teststat=teststat_str,
                                                      target='quantile'), clip_on=False)
        h_n1s = ax.axvline(qmu_exp_n1s, 0, ymax, color=color['1sigma'],
                           linestyle=linestyle,
                           label=self._resolve_label('m1sigma', teststat=teststat_str,
                                                      target='quantile'))
        h_exp = ax.axvline(qmu_exp, 0, ymax, color=color['expected'],
                           linestyle=linestyle,
                           label=self._resolve_label('expected', teststat=teststat_str,
                                                      target='quantile'))
        h_p1s = ax.axvline(qmu_exp_p1s, 0, ymax, color=color['1sigma'],
                           linestyle=linestyle,
                           label=self._resolve_label('p1sigma', teststat=teststat_str,
                                                      target='quantile'))
        h_p2s = ax.axvline(qmu_exp_p2s, 0, ymax, color=color['2sigma'],
                           linestyle=linestyle,
                           label=self._resolve_label('p2sigma', teststat=teststat_str,
                                                      target='quantile'))
        # return the plot handles
        return [h_obs, h_n2s, h_n1s, h_exp, h_p1s, h_p2s]

    def _draw_stat_annotation(self, ax, data, teststat_str:str, annotate_str:str,
                              box_domain:Optional[str]=None,
                              header_domain:Optional[str]=None,
                              header_label_target:Optional[str]=None):
        # draw the statistics box for a dataset; in comparison mode a header
        # labels the block. Positions come from the '<domain>.annotate' styles
        self.draw_annotation(ax, data, self.get_target_styles('annotate', box_domain))
        if header_domain is not None:
            ax.annotate(self._resolve_label('annotation', teststat=teststat_str,
                                            annotate=annotate_str,
                                            target=header_label_target),
                        **self.get_target_styles('annotate', header_domain))

    def _resolve_label(self, name:str, teststat:str="", annotate:str="",
                       target:Optional[str]=None) -> str:
        # look up a label template (with 'secondary'-style domain fallback) and
        # fill its {teststat}/{annotate} placeholders
        template = self.get_target_label(name, target)
        return template.format(teststat=teststat, annotate=annotate)

    def _order_legend_handles(self, quantile_handles, h_null, h_alt):
        # order the handles for the two-column legend: matplotlib fills each
        # column top-to-bottom, so emit the left column then the right column.
        # The resulting grid pairs each -/+ quantile on one row:
        #     q^obs           q^exp
        #     q^exp(-1sigma)  q^exp(+1sigma)
        #     q^exp(-2sigma)  q^exp(+2sigma)
        #     f(q|mu)         f(q|0)
        h_obs, h_n2s, h_n1s, h_exp, h_p1s, h_p2s = quantile_handles
        left_column  = [h_obs, h_n1s, h_n2s, h_null]
        right_column = [h_exp, h_p1s, h_p2s, h_alt]
        return left_column + right_column

    def _linestyle_key(self, domain:Optional[str], label:str) -> Line2D:
        # a proxy line for the legend that maps a dataset to its quantile-line
        # style (solid = primary, dashed = secondary) in a neutral color
        styles = self.get_target_styles('quantile', domain)
        styles['color'] = self.get_target_color('linestyle_key')
        styles['label'] = label
        return Line2D([], [], **styles)

    def _quantile_colors(self, domain:Optional[str]=None) -> dict:
        return {key: self.get_target_color(key, domain)
                for key in ('observed', 'expected', '1sigma', '2sigma')}

    def _can_merge_quantile_legend(self) -> bool:
        # a merged legend shows one shared set of quantile lines plus a linestyle
        # key, which is faithful only when the two datasets' quantile lines match
        # in color per quantile and are told apart by a distinct linestyle. Custom
        # styles that recolor the secondary quantiles or reuse the primary
        # linestyle break that assumption, so fall back to the full per-dataset
        # legend
        primary_ls = self.get_target_styles('quantile')['linestyle']
        secondary_ls = self.get_target_styles('quantile', 'secondary')['linestyle']
        if primary_ls == secondary_ls:
            return False
        return self._quantile_colors() == self._quantile_colors('secondary')

    def draw_legends(self, ax, primary_handles, secondary_handles=None, asymptotic_handles=None):
        if asymptotic_handles is not None:
            primary_handles = primary_handles + asymptotic_handles
        # labels come straight from the handles so proxy artists (the linestyle
        # key) that are not registered on the axes are also resolved
        # draw_legend installs its result as ax.legend_ (which is rendered once);
        # only the non-final legend needs an add_artist so it survives the next
        # ax.legend() call. Re-adding the final legend renders it twice.
        primary_leg = self.draw_legend(ax, handles=primary_handles,
                                       labels=[h.get_label() for h in primary_handles],
                                       **self.get_target_styles('legend', 'primary'))

        if secondary_handles is not None:
            # keep the primary legend on the axes; the secondary legend below
            # replaces ax.legend_
            ax.add_artist(primary_leg)
            self.draw_legend(ax, handles=secondary_handles,
                             labels=[h.get_label() for h in secondary_handles],
                             **self.get_target_styles('legend', 'secondary'))


    def draw(self, xlabel:str=r"$\~{q}_{\mu}$",
             nbins:int=75, xmax:Optional[float]=None, ymax:float=1e3,
             draw_annotation:bool=True, merge_quantile_legend:bool=True):
        """
        Parameters
        ----------
        xlabel : str, optional
            Label of the x-axis.
        nbins : int, optional
            Number of histogram bins.
        xmax : float, optional
            Upper edge of the x-axis; inferred from the data when None.
        ymax : float, optional
            Upper limit of the y-axis.
        draw_annotation : bool, default True
            Whether to draw the fit-statistics annotation in the right margin.
        merge_quantile_legend : bool, default True
            In a comparison plot, show the two datasets' shared quantile lines
            once with a solid/dashed linestyle key instead of duplicating them.
            Ignored (the full per-dataset legend is drawn) when custom styles
            give the two datasets different quantile colors or the same
            linestyle, so the merged legend would misrepresent the plot.
        """
        data_max = max([np.max(self.data['null']['data']), np.max(self.data['alt']['data'])])
        if self.sec_data is not None:
            data_max_sec = max(np.max(self.sec_data['null']['data']), np.max(self.sec_data['alt']['data']))
            data_max = max([data_max, data_max_sec])
        if xmax is None:
            xmax = math.ceil(data_max * 1.1)
        binwidth = xmax / nbins
        ax = self.draw_frame(logy=True)
        ax.set_xlabel(xlabel, **self.styles['xlabel'])
        ax.set_ylabel(f"Normalized Entries / {binwidth:.3f}", **self.styles['ylabel'])

        # draw test statistic distribution for null hypothesis
        h_null = self.draw_distribution(ax,
                                       self.data['null']['data'],
                                       self.data['null']['weight'],
                                       label=self._resolve_label('null', teststat=self.teststat_str,
                                                                 annotate=self.annotate_str),
                                       color=self.get_target_color('null'),
                                       nbins=nbins, xmax=xmax)
        # draw test statistic distribution for alternative hypothesis
        h_alt = self.draw_distribution(ax,
                               self.data['alt']['data'],
                               self.data['alt']['weight'],
                               label=self._resolve_label('alt', teststat=self.teststat_str,
                                                         annotate=self.annotate_str),
                               color=self.get_target_color('alt'),
                               nbins=nbins, xmax=xmax)
        h_quantiles = self.draw_quantiles(ax, self.data, teststat_str=self.teststat_str)
        if draw_annotation:
            header_domain = 'header' if self.sec_data is not None else None
            self._draw_stat_annotation(ax, self.data, self.teststat_str,
                                       self.annotate_str, header_domain=header_domain)

        if self.sec_data is not None:
            h_null_sec = self.draw_distribution(ax,
                                           self.sec_data['null']['data'],
                                           self.sec_data['null']['weight'],
                                           label=self._resolve_label('null', teststat=self.sec_teststat_str,
                                                                     annotate=self.sec_annotate_str,
                                                                     target='secondary'),
                                           color=self.get_target_color('null', 'secondary'),
                                           nbins=nbins, xmax=xmax)
            h_alt_sec = self.draw_distribution(ax,
                                   self.sec_data['alt']['data'],
                                   self.sec_data['alt']['weight'],
                                   label=self._resolve_label('alt', teststat=self.sec_teststat_str,
                                                             annotate=self.sec_annotate_str,
                                                             target='secondary'),
                                   color=self.get_target_color('alt', 'secondary'),
                                   nbins=nbins, xmax=xmax)
            h_quantiles_sec = self.draw_quantiles(ax, self.sec_data,
                                                  teststat_str=self.sec_teststat_str,
                                                  domain='secondary')
            if draw_annotation:
                self._draw_stat_annotation(ax, self.sec_data, self.sec_teststat_str,
                                           self.sec_annotate_str,
                                           box_domain='secondary',
                                           header_domain='secondary_header',
                                           header_label_target='secondary')
            if merge_quantile_legend and self._can_merge_quantile_legend():
                # the two datasets' quantile lines match in color and label and
                # differ only in linestyle, so show them once with a linestyle
                # key; the distributions differ in color and get their own legend
                primary_handles = self._order_legend_handles(
                    h_quantiles,
                    self._linestyle_key(None, self.annotate_str),
                    self._linestyle_key('secondary', self.sec_annotate_str))
                secondary_handles = [h_null, h_null_sec, h_alt, h_alt_sec]
            else:
                # merging disabled, or custom styles broke the shared-quantile
                # assumption: show each dataset's full set of handles
                primary_handles = self._order_legend_handles(h_quantiles, h_null, h_alt)
                secondary_handles = self._order_legend_handles(h_quantiles_sec, h_null_sec, h_alt_sec)
        else:
            primary_handles = self._order_legend_handles(h_quantiles, h_null, h_alt)
            secondary_handles = None

        ymin = ax.get_ylim()[0]

        # draw test statistic distribution from asymptotic approximation
        if (self.asymptotic_mu is not None) and (self.asymptotic_sigma is not None):
            h_asym_null, h_asym_alt = self.draw_asymptotic(ax, xmax, nbins)
            asymptotic_handles = [h_asym_null[0], h_asym_alt[0]]
        else:
            asymptotic_handles = None

        ax.set_xlim([0, xmax])
        ax.set_ylim([ymin, ymax])

        self.draw_legends(ax, primary_handles, secondary_handles, asymptotic_handles)

        return ax
