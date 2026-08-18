from typing import Optional, Union
import math

import numpy as np
from matplotlib.lines import Line2D

from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat, as_instance_of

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
        },
        # the -2 sigma quantile line is drawn unclipped; per-leaf
        # '<leaf>.quantile' entries layer over the dataset's 'quantile'
        # entry (see draw_quantiles)
        'm2sigma.quantile': {
            'clip_on': False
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

    # the entries are templates; the placeholder syntax is documented in
    # docs/plotting/label-templates.md
    LABEL_MAP = {
        # the test-statistic LaTeX string and the distribution-source tag
        # ('toys' / 'asimov' / ...), filled into the %(teststat)s / %(source)s
        # placeholders of the labels below; the secondary dataset's variants
        # live under the 'secondary' domain
        'teststat': r'\~{q}_{\mu}',
        'source': r'toys',
        'secondary.teststat': r'\~{q}_{\mu}',
        'secondary.source': r'toys',
        # test-statistic distributions; placeholders: %(teststat)s, %(source)s
        'null': r'$f(%(teststat)s|\mu)$ %(source)s',
        'alt': r'$f(%(teststat)s|0)$ %(source)s',
        # asymptotic-approximation curves; placeholder: %(teststat)s
        'asymptotic.null': r'$f(%(teststat)s|\mu)$ asymptotic',
        'asymptotic.alt': r'$f(%(teststat)s|0)$ asymptotic',
        # quantile marker lines; placeholder: %(teststat)s
        'quantile.observed': r'$%(teststat)s^{obs}$',
        'quantile.m2sigma': r'$%(teststat)s^{exp}(-2\sigma)$',
        'quantile.m1sigma': r'$%(teststat)s^{exp}(-1\sigma)$',
        'quantile.expected': r'$%(teststat)s^{exp}$',
        'quantile.p1sigma': r'$%(teststat)s^{exp}(+1\sigma)$',
        'quantile.p2sigma': r'$%(teststat)s^{exp}(+2\sigma)$',
        # comparison-plot stats-box header; placeholders: %(teststat)s, %(source)s
        'header': r'$%(teststat)s$ %(source)s',
        # the stats-box text (see draw_annotation); the %(source)s tag and the
        # per-draw toy counts / p-values fill the placeholders
        'stats_box': '\n'.join([
            r'     # converged null : %(null_converged)s',
            r'     # converged alt   : %(alt_converged)s',
            r'$p_{\mu}^{obs}$(%(source)s)    = %(obs_pmu).4f $\pm$ %(obs_pmu_err).4f',
            r'$p_{b}^{obs}$(%(source)s)    = %(obs_pb).4f $\pm$ %(obs_pb_err).4f',
            r'$CL_s^{obs}$(%(source)s)  = %(obs_CLs).4f $\pm$ %(obs_CLs_err).4f',
            r'$p_{\mu}^{exp}$(%(source)s)    = %(exp_pmu).4f $\pm$ %(exp_pmu_err).4f',
            r'$p_{b}^{exp}$(%(source)s)    = %(exp_pb).4f $\pm$ %(exp_pb_err).4f',
            r'$CL_s^{exp}$(%(source)s)  = %(exp_CLs).4f $\pm$ %(exp_CLs_err).4f',
        ]),
    }

    parse_dataset = staticmethod(as_instance_of(dict))
    DATA_FORMAT = DataFormat.MAPPING

    @classmethod
    def extract_data(cls, result:"ROOT.RooStats.HypoTestResult") -> dict:
        """
        Read a hypothesis test result into the form the plot draws.

        Parameters
        ----------
        result : ROOT.RooStats.HypoTestResult
            The hypothesis test result.

        Returns
        -------
        dict
            The null and alternative distributions with their weights, the
            observed test statistic and confidence levels, and the expected
            quantiles, keyed 'null', 'alt', 'observed' and 'expected'.
        """
        from quickstats.utils.roostats_utils import get_hypotest_data
        return get_hypotest_data(result)

    def parse_data(self, data:Union[dict, "ROOT.RooStats.HypoTestResult"]) -> dict:
        """Read a hypothesis test result into the standard form, and take
        that form as given."""
        if not isinstance(data, dict):
            data = self.extract_data(data)
        return super().parse_data(data)

    def __init__(self, data:Union[dict, "ROOT.RooStats.HypoTestResult"],
                 sec_data:Optional[Union[dict, "ROOT.RooStats.HypoTestResult"]]=None,
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 config:Optional[dict]=None,
                 styles_map:Optional[dict]=None,
                 analysis_label_options:Optional[Union[dict, str]]='default',
                 template:Optional[Union[dict, str]]=None,
                 figure_index:Optional[int]=None,
                 verbosity:Union[int, str]='INFO'):
        """
        Parameters
        ----------
        data : dict or ROOT.RooStats.HypoTestResult
            The distributions to plot: either a hypothesis test result, read
            into the standard form by :meth:`extract_data`, or that form
            itself (the 'null', 'alt', 'observed' and 'expected' entries).
        sec_data : dict or ROOT.RooStats.HypoTestResult, optional
            A secondary result overlaid for comparison, in either form.
        color_map : dict, optional
            Overrides for the standard colors, keyed by 'null', 'alt', the
            quantile-line keys 'observed', 'expected', '1sigma', '2sigma',
            and the secondary-result variants under the 'secondary' domain
            ('secondary.null', 'secondary.alt'). A key without a
            domain-scoped entry falls back to the standard color.
        label_map : dict, optional
            Overrides for the legend / header label templates. Recognised keys:

            - ``'teststat'`` / ``'source'``: the test-statistic LaTeX string
              and the distribution-source tag (``'toys'`` / ``'asimov'`` /
              ...), filled automatically into the ``%(teststat)s`` /
              ``%(source)s`` placeholders of the templates below;
            - ``'null'`` / ``'alt'``: test-statistic distributions
              (``%(teststat)s``, ``%(source)s``);
            - ``'asymptotic.null'`` / ``'asymptotic.alt'``: asymptotic
              curves (``%(teststat)s``);
            - ``'quantile.observed'``, ``'quantile.expected'``,
              ``'quantile.m2sigma'``, ``'quantile.m1sigma'``,
              ``'quantile.p1sigma'``, ``'quantile.p2sigma'``: quantile
              marker lines (``%(teststat)s``);
            - ``'header'``: comparison-plot stats-box header
              (``%(teststat)s``, ``%(source)s``);
              (``%(teststat)s``; the per-draw ``%(binwidth).3f``);
            - ``'stats_box'``: the stats-box text (``%(source)s`` and the
              per-draw toy counts / p-values).

            Secondary-result labels are resolved under the ``'secondary'``
            domain (e.g. ``'secondary.null'``, ``'secondary.teststat'``); a
            key without a domain-scoped entry falls back to the base key.
        styles : dict or str, optional
            Global styles for plot elements.
        config : dict, optional
            Plot configuration overrides. See
            :attr:`TestStatisticDistributionPlot.CONFIG`.
        styles_map : dict, optional
            Per-domain style overrides, merged over `styles`.
        analysis_label_options : dict or str, optional
            Options for analysis-label rendering.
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
        super().__init__(color_map=color_map, label_map=label_map, styles=styles,
                         config=config, styles_map=styles_map,
                         analysis_label_options=analysis_label_options,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)

        self.load_data(data)
        # the secondary distributions (for the comparison plot) are read the
        # same way, but are a second dataset rather than the plot's data
        self.sec_data = None if sec_data is None else self.parse_data(sec_data)

        self.asymptotic_mu = None
        self.asymptotic_sigma = None

    def draw_distribution(self, ax, data, weight,
                          target:Optional[str]=None,
                          nbins:int=75, xmax:float=40.):
        n, bins   = np.histogram(data, bins=nbins, range=(0, xmax),
                                 density=False, weights=weight/weight.sum())
        bin_centers  = 0.5*(bins[1:] + bins[:-1])
        bin_width    = bin_centers[1] - bin_centers[0]
        # the colour and the (template-resolved) label both come from
        # get_target_styles for the domain, via color_map / label_map
        styles = self.get_target_styles('errorbar', target)
        h = ax.errorbar(bin_centers, n, xerr=0.5*bin_width,
                        yerr = (n/weight.sum())**0.5, **styles)
        # register under the target name so the legend resolves this handle by
        # name from the shared legend_data registry
        self.update_legend_handles({target: h})
        return {target: h}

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
        # the asymptotic curves reuse the null / alt hue via color_map fallback
        # (no 'asymptotic.<key>' colour entry); the label (with %(teststat)s filled)
        # is injected by get_target_styles from the 'asymptotic.<key>' domain
        null_styles = self.get_target_styles('plot', 'asymptotic.null')
        h_asym_null = ax.plot(bin_centers, asym_curve_null, **null_styles)
        alt_styles = self.get_target_styles('plot', 'asymptotic.alt')
        h_asym_alt  = ax.plot(bin_centers, asym_curve_alt, **alt_styles)
        handles = {'asymptotic.null': h_asym_null[0], 'asymptotic.alt': h_asym_alt[0]}
        self.update_legend_handles(handles)
        return handles

    def draw_annotation(self, ax, data, styles, target:Optional[str]=None):
        # the stats-box text resolves from the 'stats_box' label template with
        # the toy counts and p-values as per-draw values; the %(source)s tag
        # resolves under the dataset target ('secondary.source' falling back
        # to 'source')
        values = {
            'null_converged': data['null']['size'],
            'alt_converged': data['alt']['size'],
            'obs_pmu': data['observed']['CLsplusb'],
            'obs_pmu_err': data['observed']['CLsplusbError'],
            'obs_pb': 1 - data['observed']['CLb'],
            'obs_pb_err': data['observed']['CLbError'],
            'obs_CLs': data['observed']['CLs'],
            'obs_CLs_err': data['observed']['CLsError'],
            'exp_pmu': data['expected']['CLsplusb'],
            'exp_pmu_err': data['expected']['CLsplusbError'],
            'exp_pb': 1 - data['expected']['CLb'],
            'exp_pb_err': data['expected']['CLbError'],
            'exp_CLs': data['expected']['CLs'],
            'exp_CLs_err': data['expected']['CLsError'],
        }
        text = self.get_target_label('stats_box', target, values=values)
        ax.annotate(text, **styles)


    def draw_quantiles(self, ax, data,
                       target:Optional[str]=None, ymax:float=0.7):
        # each quantile line shares the dataset's 'quantile' styles (its
        # linestyle); any per-leaf '<leaf>.quantile' entry (e.g. the m2sigma
        # clip_on), then the colour (per quantile leaf) and label, layer on a
        # copy, splatted once. The label resolves from 'quantile.<leaf>', with
        # %(teststat)s filled under the dataset target
        base_styles = self.get_target_styles('quantile', target)

        def draw_line(x, color_key, label_key):
            leaf = f'{target}.{label_key}' if target else label_key
            styles = dict(base_styles)
            styles.update(self.get_target_styles('quantile', leaf, merge=False))
            styles['color'] = self.get_target_color(color_key, target)
            styles['label'] = self.get_target_label(f'quantile.{label_key}', target)
            styles.setdefault('ymin', 0)
            styles.setdefault('ymax', ymax)
            return ax.axvline(x, **styles)

        qmu_obs = data['observed']['teststat']
        qmu_exp = data['expected']['teststat'][0]
        qmu_exp_n2s = data['expected']['teststat'][-2]
        qmu_exp_n1s = data['expected']['teststat'][-1]
        qmu_exp_p1s = data['expected']['teststat'][1]
        qmu_exp_p2s = data['expected']['teststat'][2]
        # a named handle map keyed by quantile leaf; registered under the dataset
        # target, so each entry resolves in the legend as '<leaf>' for the primary
        # (target=None) and '<target>.<leaf>' for the secondary dataset
        handles = {
            'observed': draw_line(qmu_obs,     'observed', 'observed'),
            'm2sigma':  draw_line(qmu_exp_n2s, '2sigma',   'm2sigma'),
            'm1sigma':  draw_line(qmu_exp_n1s, '1sigma',   'm1sigma'),
            'expected': draw_line(qmu_exp,     'expected', 'expected'),
            'p1sigma':  draw_line(qmu_exp_p1s, '1sigma',   'p1sigma'),
            'p2sigma':  draw_line(qmu_exp_p2s, '2sigma',   'p2sigma'),
        }
        self.update_legend_handles(handles, domain=target)
        return handles

    def _draw_stat_annotation(self, ax, data,
                              box_domain:Optional[str]=None,
                              header_domain:Optional[str]=None,
                              header_label_target:Optional[str]=None):
        # draw the statistics box for a dataset; in comparison mode a header
        # labels the block. Positions come from the '<domain>.annotate' styles
        self.draw_annotation(ax, data,
                             self.get_target_styles('annotate', box_domain),
                             target=box_domain)
        if header_domain is not None:
            ax.annotate(self.get_target_label('header', header_label_target),
                        **self.get_target_styles('annotate', header_domain))

    @staticmethod
    def _paired_targets(slot_left, slot_right, target=None):
        # order the legend target names for the two-column legend: matplotlib
        # fills each column top-to-bottom, so emit the left column then the
        # right column. The resulting grid pairs each -/+ quantile on one row:
        #     q^obs           q^exp
        #     q^exp(-1sigma)  q^exp(+1sigma)
        #     q^exp(-2sigma)  q^exp(+2sigma)
        #     <slot_left>     <slot_right>
        # the quantile leaves take the dataset's `target` prefix; slot_left /
        # slot_right are already-full registry keys (the distributions, or the
        # linestyle keys in merged mode)
        prefix = f'{target}.' if target else ''
        left_column  = [f'{prefix}observed', f'{prefix}m1sigma', f'{prefix}m2sigma', slot_left]
        right_column = [f'{prefix}expected', f'{prefix}p1sigma', f'{prefix}p2sigma', slot_right]
        return left_column + right_column

    def _linestyle_key(self, target:Optional[str], label:str) -> Line2D:
        # a proxy line for the legend that maps a dataset to its quantile-line
        # style (solid = primary, dashed = secondary) in a neutral color
        styles = self.get_target_styles('quantile', target)
        styles['color'] = self.get_target_color('linestyle_key')
        styles['label'] = label
        return Line2D([], [], **styles)

    def _quantile_colors(self, target:Optional[str]=None) -> dict:
        return {key: self.get_target_color(key, target)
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

    def draw_legends(self, ax, primary_targets, secondary_targets=None):
        # render each legend from the named legend_data registry in the given
        # target order (handles and labels resolve by name, no positional lists).
        # draw_legend installs its result as ax.legend_ (rendered once); only the
        # non-final legend needs an add_artist so it survives the next
        # ax.legend() call. Re-adding the final legend renders it twice.
        primary_leg = self.draw_legend(ax, targets=primary_targets,
                                       **self.get_target_styles('legend', 'primary'))

        if secondary_targets is not None:
            # keep the primary legend on the axes; the secondary legend below
            # replaces ax.legend_
            ax.add_artist(primary_leg)
            self.draw_legend(ax, targets=secondary_targets,
                             **self.get_target_styles('legend', 'secondary'))


    def draw(self, xlabel:str=r'$%(teststat)s$',
             nbins:int=75, xmax:Optional[float]=None, ymax:float=1e3,
             draw_annotation:bool=True, merge_quantile_legend:bool=True,
             ylabel:str='Normalized Entries / %(binwidth).3f'):
        """
        Parameters
        ----------
        xlabel : str, default ``'$%(teststat)s$'``
            Label of the x-axis; a ``%(teststat)s`` placeholder is filled
            with the label map's ``'teststat'`` entry.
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
        ylabel : str, default ``'Normalized Entries / %(binwidth).3f'``
            Label of the y-axis; a ``%(binwidth)`` placeholder is filled
            with this draw's bin width.
        """
        data_max = max([np.max(self.data['null']['data']), np.max(self.data['alt']['data'])])
        if self.sec_data is not None:
            data_max_sec = max(np.max(self.sec_data['null']['data']), np.max(self.sec_data['alt']['data']))
            data_max = max([data_max, data_max_sec])
        if xmax is None:
            xmax = math.ceil(data_max * 1.1)
        binwidth = xmax / nbins
        # the label defaults carry placeholders; a label without one (or a
        # user label with stray % characters) passes through unchanged
        def fill(template, values):
            try:
                return template % values
            except (KeyError, TypeError, ValueError):
                return template
        xlabel = fill(xlabel, {'teststat': self.get_target_label('teststat') or ''})
        ylabel = fill(ylabel, {'binwidth': binwidth})
        ax = self.draw_frame(logy=True)
        self.draw_axis_labels(ax, xlabel=xlabel, ylabel=ylabel)

        # draw test statistic distribution for null hypothesis
        self.draw_distribution(ax,
                               self.data['null']['data'],
                               self.data['null']['weight'],
                               target='null',
                               nbins=nbins, xmax=xmax)
        # draw test statistic distribution for alternative hypothesis
        self.draw_distribution(ax,
                               self.data['alt']['data'],
                               self.data['alt']['weight'],
                               target='alt',
                               nbins=nbins, xmax=xmax)
        self.draw_quantiles(ax, self.data)
        if draw_annotation:
            header_domain = 'header' if self.sec_data is not None else None
            self._draw_stat_annotation(ax, self.data, header_domain=header_domain)

        # every draw call above registers its handles by name in legend_data;
        # the legends below select and order them by target name (no positional
        # handle lists). The two-column primary legend pairs each -/+ quantile,
        # with the two distributions (or the linestyle keys when merged) in the
        # fourth / eighth slots.
        if self.sec_data is not None:
            self.draw_distribution(ax,
                                   self.sec_data['null']['data'],
                                   self.sec_data['null']['weight'],
                                   target='secondary.null',
                                   nbins=nbins, xmax=xmax)
            self.draw_distribution(ax,
                                   self.sec_data['alt']['data'],
                                   self.sec_data['alt']['weight'],
                                   target='secondary.alt',
                                   nbins=nbins, xmax=xmax)
            self.draw_quantiles(ax, self.sec_data, target='secondary')
            if draw_annotation:
                self._draw_stat_annotation(ax, self.sec_data,
                                           box_domain='secondary',
                                           header_domain='secondary_header',
                                           header_label_target='secondary')
            if merge_quantile_legend and self._can_merge_quantile_legend():
                # the two datasets' quantile lines match in color and label and
                # differ only in linestyle, so show them once with a linestyle
                # key; the distributions differ in color and get their own legend
                self.update_legend_handles({
                    'linestyle_key.primary': self._linestyle_key(
                        None, self.get_target_label('source')),
                    'linestyle_key.secondary': self._linestyle_key(
                        'secondary', self.get_target_label('source', 'secondary')),
                })
                primary_targets = self._paired_targets(
                    'linestyle_key.primary', 'linestyle_key.secondary')
                secondary_targets = ['null', 'secondary.null', 'alt', 'secondary.alt']
            else:
                # merging disabled, or custom styles broke the shared-quantile
                # assumption: show each dataset's full set of handles
                primary_targets = self._paired_targets('null', 'alt')
                secondary_targets = self._paired_targets(
                    'secondary.null', 'secondary.alt', target='secondary')
        else:
            primary_targets = self._paired_targets('null', 'alt')
            secondary_targets = None

        ymin = ax.get_ylim()[0]

        # draw test statistic distribution from asymptotic approximation
        if (self.asymptotic_mu is not None) and (self.asymptotic_sigma is not None):
            self.draw_asymptotic(ax, xmax, nbins)
            primary_targets = primary_targets + ['asymptotic.null', 'asymptotic.alt']

        self.draw_axis_components(ax, xlim=(0, xmax), ylim=(ymin, ymax))

        # render any framework-registered artists (add_hline, ...) before the legend
        self.finalize()
        self.draw_legends(ax, primary_targets, secondary_targets)

        return ax
