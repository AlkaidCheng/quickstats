import math
import sys
from typing import Optional, Union

import numpy as np
from matplotlib.lines import Line2D

from quickstats.core.scopes import ScopeMap, scope_applies_to
from quickstats.plots import AbstractPlot
from quickstats.plots.core import DataFormat
from quickstats.plots.artists import get_artist_color_keys
from quickstats.concepts import HypoTestData


class TestStatisticDistributionPlot(AbstractPlot):
    r"""
    Plot the distributions of a hypothesis test statistic under the
    signal-plus-background (null) and background-only (alternative)
    hypotheses — in the typical use case, the toys of one frequentist
    CLs hypothesis test — with the observed and expected test
    statistics marked as vertical quantile lines.

    Each record (one hypothesis test, a
    :class:`~quickstats.concepts.HypoTestData`) draws its two
    distributions as binned points with error bars on a logarithmic y
    axis, quantile lines at the observed test statistic and at the
    expected one with its one- and two-sigma variations, and a
    statistics box of toy counts and p-values in the right margin.
    Named records overlay on the same axes, told apart by color and
    linestyle, each with its own statistics box; the quantile lines of
    all records share one legend block when their styles allow it.

    Examples
    --------
    One hypothesis test built from plain arrays of toy test
    statistics::

        import numpy as np
        from quickstats.concepts import HypoTestData, HypoTestPValues
        from quickstats.plots import TestStatisticDistributionPlot

        rng = np.random.default_rng(1)
        null = rng.chisquare(1, 2000)
        alt = 1.5 * rng.chisquare(1, 2000)
        pvalues = HypoTestPValues(
            CLsplusb=0.06, CLsplusbError=0.011, CLb=0.5,
            CLbError=0.014, CLs=0.12, CLsError=0.022)
        frequentist = HypoTestData(
            null_teststats=null, null_weights=np.ones_like(null),
            alt_teststats=alt, alt_weights=np.ones_like(alt),
            observed_teststat=2.3, observed_pvalues=pvalues,
            expected_teststats={-2: 0.9, -1: 1.4, 0: 2.1,
                                1: 3.0, 2: 4.1},
            expected_pvalues=pvalues)
        TestStatisticDistributionPlot(frequentist).draw()

    The test-statistic symbol and the distribution-source tag fill the
    axis, legend and statistics-box labels; the quantile lines restyle
    through the ``quantile`` styles entry::

        TestStatisticDistributionPlot(
            frequentist,
            label_map={'teststat': r'q_{\mu}', 'source': 'toys'},
            styles={'quantile': {'linewidth': 2}},
        ).draw(xmax=12)

    Results from frequentist and hybrid calculations can be compared as
    named records. Colors and linestyles distinguish them automatically;
    prefix an option with a record name to customize one result::

        hybrid = HypoTestData(
            null_teststats=null + 0.5, null_weights=np.ones_like(null),
            alt_teststats=alt + 0.5, alt_weights=np.ones_like(alt),
            observed_teststat=2.8, observed_pvalues=pvalues,
            expected_teststats={-2: 1.4, -1: 1.9, 0: 2.6,
                                1: 3.5, 2: 4.6},
            expected_pvalues=pvalues)
        TestStatisticDistributionPlot(
            {'frequentist': frequentist, 'hybrid': hybrid},
            color_map={'hybrid.null': '#1E8449'},
            label_map={
                'frequentist': 'Frequentist',
                'hybrid': 'Hybrid',
            },
        ).draw()
    """

    # names the class already uses for the things it draws. A record takes
    # its name as the prefix of its own keys ('<record>.null'), so a record
    # named after one of these would collide with it and silently take that
    # object's colors, labels and styles.
    RESERVED_NAMES = frozenset({
        'null', 'alt', 'observed', 'expected',
        '1sigma', '2sigma', 'm1sigma', 'm2sigma', 'p1sigma', 'p2sigma',
        'quantile', 'asymptotic', 'linestyle_key',
        'header', 'stats_box', 'teststat', 'source',
        'record_distribution',
        'quantiles', 'distributions',
        # the positional color domains ('dataset_2.null', ...) name records
        # by drawing position, so a record of that shape would take the
        # colors of whichever record draws there
        r'dataset_\d+',
    })

    DATA_FORMAT = DataFormat.ANY

    STYLES = {
        # the legend's top-left corner is anchored at 58% of the axes
        # width, so the block sits in the upper right of the plot; when
        # several records are drawn, each record's legend stacks below the
        # previous one by the 'record_offsets' config
        'legend': {
            'fontsize': 12,
            'ncol': 2,
            'loc': 'upper left',
            'bbox_to_anchor': (0.58, 0.99)
        },
        'distributions.legend': {
            'ncol': 1,
        },
        # the statistics annotation sits in the right margin (outside the
        # axes) via the native ax.annotate 'xy' / 'xycoords' options; a named
        # record's block carries a header above its value box (the
        # 'header.annotate' entry), and each block after the first stacks
        # below the previous one by the 'record_offsets' config
        'annotate':{
            'fontsize': 12,
            'horizontalalignment': 'left',
            'verticalalignment': 'top',
            'xycoords': 'axes fraction',
            'bbox': {'facecolor': 'white', 'edgecolor': 'white', 'pad': 5, 'alpha': 0.8},
            'xy': (1.02, 0.94)
        },
        'header.annotate': {
            'xy': (1.02, 1.0)
        },
        'errorbar': {
            "zorder": 999
        },
        # the quantile marker lines are vertical lines (ax.axvline), so this
        # entry takes line options. All lines of one record share it; each
        # further record instead takes the next 'record_linestyles' config
        # entry, unless a '<record>.quantile' entry sets its own
        'quantile': {
            'linestyle': '-'
        },
        # a '<leaf>.quantile' entry styles one marker line: here the -2 sigma
        # line, which is drawn unclipped so it stays visible at the axes edge
        'm2sigma.quantile': {
            'clip_on': False
        }
    }

    COLOR_MAP = {
        # test-statistic distributions: blue = f(q|mu), red = f(q|0)
        'null': '#3B6FB6',
        'alt': '#C0392B',
        # overlaid records are told apart by position: the second record
        # drawn takes the 'dataset_2' colors, the third 'dataset_3', and so
        # on. An entry naming the record itself ('<dataset>.null') wins over
        # its positional entry. A record drawn past the last position below
        # repeats the base colors, so draw warns and asks for the entries
        'dataset_2.null': '#9DC3E6',
        'dataset_2.alt': '#F1A9A0',
        'dataset_3.null': '#96D6D0',
        'dataset_3.alt': '#F5CBA7',
        'dataset_4.null': '#C5AEDC',
        'dataset_4.alt': '#B3B6B7',
        # quantile marker lines
        'observed': '#1A1A1A',
        'expected': '#6C4AB6',
        '1sigma': '#43A047',
        '2sigma': '#E1A100',
        # neutral swatch for the linestyle key (linestyle = record)
        'linestyle_key': '#333333'
    }

    # the entries are templates; the placeholder syntax is documented in
    # docs/plotting/label-templates.md
    LABEL_MAP = {
        # the test-statistic LaTeX string and the distribution-source tag
        # ('toys' / 'asimov' / ...), filled into the %(teststat)s / %(source)s
        # placeholders of the labels below; a named record's variants live
        # under its dataset domain ('<dataset>.teststat', '<dataset>.source')
        'teststat': r'\~{q}_{\mu}',
        'source': r'toys',
        # test-statistic distributions; placeholders: %(teststat)s, %(source)s
        'null': r'$f(%(teststat)s|\mu)$ %(source)s',
        'alt': r'$f(%(teststat)s|0)$ %(source)s',
        # complete legend entry for a null or alternative distribution under
        # a named record when no '<record>.null' / '<record>.alt' label is
        # supplied; placeholders: %(record)s, %(distribution)s
        'record_distribution': r'%(record)s: %(distribution)s',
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
        # stats-box header of a named record; placeholders: %(teststat)s,
        # %(source)s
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

    CONFIG = {
        # linestyles telling overlaid records apart: the i-th drawn record's
        # quantile lines take the i-th entry, unless a styles entry scoped to
        # the record pins one (the first entry is the base solid style)
        'record_linestyles': ('-', '--', '-.', ':'),
        # axes-fraction drop of each record block after the first: the
        # statistics box with its header, and the record's legend
        'record_offsets': {'annotation': 0.44, 'legend': 0.26},
    }

    @classmethod
    def extract_data(cls, result:"ROOT.RooStats.HypoTestResult") -> HypoTestData:
        """
        Read a hypothesis test result into a
        :class:`~quickstats.concepts.HypoTestData` container.

        Parameters
        ----------
        result : ROOT.RooStats.HypoTestResult
            The hypothesis test result.

        Returns
        -------
        HypoTestData
        """
        return HypoTestData.from_result(result)

    @classmethod
    def parse_dataset(
        cls,
        data:Union[HypoTestData, "ROOT.RooStats.HypoTestResult"],
    ) -> HypoTestData:
        """
        Read one hypothesis-test record: a
        :class:`~quickstats.concepts.HypoTestData` is taken as is, and a
        ``ROOT.RooStats.HypoTestResult`` is converted.

        Parameters
        ----------
        data : HypoTestData or ROOT.RooStats.HypoTestResult
            The record.

        Returns
        -------
        HypoTestData

        Raises
        ------
        TypeError
            If the input is neither form.
        """
        if isinstance(data, HypoTestData):
            return data
        # a HypoTestResult instance can only exist with ROOT loaded, so an
        # absent ROOT module refuses without importing it
        ROOT = sys.modules.get('ROOT')
        if (ROOT is not None) and isinstance(data, ROOT.RooStats.HypoTestResult):
            return HypoTestData.from_result(data)
        raise TypeError(
            f'cannot read {type(data).__name__} as a hypothesis-test '
            'record: pass a HypoTestData or a ROOT.RooStats.HypoTestResult'
        )

    def __init__(self, data:Union[HypoTestData, dict, "ROOT.RooStats.HypoTestResult"],
                 color_map:Optional[dict]=None,
                 label_map:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 config:Optional[dict]=None,
                 styles_map:Optional[dict]=None,
                 template:Optional[Union[dict, str]]=None,
                 figure_index:Optional[int]=None,
                 verbosity:Union[int, str]='INFO'):
        """
        Parameters
        ----------
        data : HypoTestData, ROOT.RooStats.HypoTestResult or dict
            What to plot: one hypothesis-test record (a
            :class:`~quickstats.concepts.HypoTestData`; a ROOT result is
            converted), or a dict of named records to overlay, e.g.
            ``{'frequentist': frequentist_result,
            'hybrid': hybrid_result}``, whose values may also be ROOT
            results. Overlaid
            records are told apart automatically: distinguishing colors
            and linestyles, stacked legends and stats boxes. Any color,
            label or style option below applies to a single record when
            prefixed with its name, e.g. ``{'hybrid.null': 'r'}``.
        color_map : dict, optional
            Color overrides. A key takes one of two forms: ``<key>``
            colors that object everywhere ('null' and 'alt' for the
            distributions; 'observed', 'expected', '1sigma', '2sigma'
            for the quantile lines), and ``<record>.<key>`` colors it
            for one record only, by its name (``'hybrid.null'``) or by
            the order it is drawn in — ``'dataset_2.null'`` colors
            whichever record is drawn second, which is how overlaid
            records are told apart by default. When two entries apply
            to the same object, the two-part key overrides the bare
            one, and a record's name overrides its position in the
            drawing order.
        label_map : dict, optional
            Text overrides for the legend, x-axis test-statistic symbol and
            statistics boxes. The ``'null'`` and ``'alt'`` keys set the
            distribution legend text used by every record. A record name
            alone changes how that record is identified in the legend, e.g.
            ``{'hybrid': 'Hybrid'}``. A ``'<record>.null'`` or
            ``'<record>.alt'`` key supplies the complete distribution legend
            text for that record and overrides the corresponding bare key;
            for example, ``{'hybrid.null': 'Hybrid null toys'}``.

            When a named record uses the shared ``'null'`` or ``'alt'``
            text, ``'record_distribution'`` formats its complete legend
            entry from the record's displayed name and the distribution
            text. The default ``'%(record)s: %(distribution)s'`` produces,
            for example, ``'Hybrid: $f(\\~{q}_{\\mu}|\\mu)$ toys'``. A
            custom value such as ``'%(distribution)s (%(record)s)'`` places
            the record name last. This formatting applies to every named
            record, including a data mapping containing one record. A single
            unnamed record uses the bare ``'null'`` and ``'alt'`` text.

            Other keys: 'teststat' (the test-statistic LaTeX string) and
            'source' ('toys', 'asimov', ...), which fill the
            ``%(teststat)s`` / ``%(source)s`` placeholders in every other
            label; 'header' / 'stats_box' (a record's stats-box header and
            body); 'quantile.observed',
            'quantile.expected', 'quantile.m2sigma', ... (the quantile
            legend labels).
        styles : dict or str, optional
            Style overrides: 'quantile' for the quantile marker lines,
            which are vertical lines and so take line options
            (``linestyle``, ``linewidth``, ``alpha``, ...),
            'errorbar' for the distributions, 'annotate' for the stats
            boxes, 'legend' for the legends, e.g.
            ``{'quantile': {'linewidth': 2}}``. See :attr:`STYLES` for
            the defaults.
        config : dict, optional
            Configuration overrides. 'record_linestyles' lists the
            quantile linestyle of each drawn record in order;
            'record_offsets' sets how far each record's stats box
            ('annotation') and legend ('legend') sit below the previous
            one, in axes fractions. See :attr:`AbstractPlot.CONFIG` for
            the framework options.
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
        super().__init__(data=data,
                         color_map=color_map,
                         label_map=label_map,
                         styles=styles,
                         config=config, styles_map=styles_map,
                         template=template,
                         figure_index=figure_index,
                         verbosity=verbosity)

        self.asymptotic_mu = None
        self.asymptotic_sigma = None

    def draw_distribution(self, ax, data, weight,
                          target:Optional[str]=None,
                          nbins:int=75, xmax:float=40.,
                          color=None):
        """Draw one test-statistic distribution as a binned errorbar series
        and add it to the legend under `target`.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to draw on.
        data, weight : numpy.ndarray
            The sampled test statistics and their weights.
        target : str, optional
            The styling / legend key of the distribution ('null', 'alt', or
            the record-scoped '<dataset>.<key>').
        nbins : int, default 75
            Number of histogram bins.
        xmax : float, default 40.
            Upper edge of the histogram range.
        color : color, optional
            A derived color assigned over the resolved styles (the
            positional color of a record after the first).
        """
        n, bins   = np.histogram(data, bins=nbins, range=(0, xmax),
                                 density=False, weights=weight/weight.sum())
        bin_centers  = 0.5*(bins[1:] + bins[:-1])
        bin_width    = bin_centers[1] - bin_centers[0]
        # the color and the (template-resolved) label both come from
        # get_target_styles for the domain, via color_map / label_map
        styles = self.get_target_styles('errorbar', target)
        if target is not None:
            record, distribution = self.label_map.split(target)
            if record is not None and not self._has_record_override(
                self.label_map,
                distribution,
                record,
            ):
                distribution_label = styles.get('label')
                if distribution_label is not None:
                    record_label = self.get_target_label(record) or record
                    styles['label'] = self.get_target_label(
                        'record_distribution',
                        record,
                        values={
                            'record': record_label,
                            'distribution': distribution_label,
                        },
                    )
        if color is not None:
            for color_key in get_artist_color_keys('errorbar'):
                styles[color_key] = color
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
        # (no 'asymptotic.<key>' color entry); the label (with %(teststat)s filled)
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
        # resolves under the record's dataset target ('<dataset>.source'
        # falling back to 'source')
        observed, expected = data.observed_pvalues, data.expected_pvalues
        values = {
            'null_converged': data.null_size,
            'alt_converged': data.alt_size,
            'obs_pmu': observed.pmu,
            'obs_pmu_err': observed.pmu_error,
            'obs_pb': observed.pb,
            'obs_pb_err': observed.pb_error,
            'obs_CLs': observed.CLs,
            'obs_CLs_err': observed.CLsError,
            'exp_pmu': expected.pmu,
            'exp_pmu_err': expected.pmu_error,
            'exp_pb': expected.pb,
            'exp_pb_err': expected.pb_error,
            'exp_CLs': expected.CLs,
            'exp_CLs_err': expected.CLsError,
        }
        text = self.get_target_label('stats_box', target, values=values)
        ax.annotate(text, **styles)

    def _record_quantile_styles(self, target:Optional[str]=None,
                                index:int=0) -> dict:
        """The quantile-line styles of one record: the record-resolved
        'quantile' entry. A record after the first whose resolution leaves
        the record-independent linestyle takes the 'record_linestyles'
        config entry of its position instead."""
        styles = self.get_target_styles('quantile', target)
        if index:
            default = self.get_target_styles('quantile').get('linestyle')
            if styles.get('linestyle') == default:
                linestyles = self.get_target_config('record_linestyles')
                styles['linestyle'] = linestyles[index % len(linestyles)]
        return styles

    def draw_quantiles(self, ax, data,
                       target:Optional[str]=None, ymax:float=0.7,
                       index:int=0):
        """Draw one record's quantile marker lines and add them to the
        legend under the record's name.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to draw on.
        data : dict
            The record the quantiles are read from.
        target : str, optional
            The record's dataset name; None for a single unnamed record.
        ymax : float, default 0.7
            Upper extent of the lines, in axes fraction.
        index : int, default 0
            The record's position among the drawn records; records after
            the first take the distinguishing default linestyle (see the
            'record_linestyles' config).
        """
        # each quantile line shares the record's 'quantile' styles (its
        # linestyle); any per-leaf '<leaf>.quantile' entry (e.g. the m2sigma
        # clip_on), then the color (per quantile leaf) and label, layer on a
        # copy, splatted once. The label resolves from 'quantile.<leaf>', with
        # %(teststat)s filled under the record's dataset target
        base_styles = self._record_quantile_styles(target, index)

        def draw_line(x, color_key, label_key):
            leaf = f'{target}.{label_key}' if target else label_key
            styles = dict(base_styles)
            styles.update(self.get_target_styles('quantile', leaf, merge=False))
            styles['color'] = self.get_target_color(color_key, target)
            styles['label'] = self.get_target_label(f'quantile.{label_key}', target)
            styles.setdefault('ymin', 0)
            styles.setdefault('ymax', ymax)
            return ax.axvline(x, **styles)

        qmu_obs = data.observed_teststat
        qmu_exp = data.expected_teststat(0)
        qmu_exp_n2s = data.expected_teststat(-2)
        qmu_exp_n1s = data.expected_teststat(-1)
        qmu_exp_p1s = data.expected_teststat(1)
        qmu_exp_p2s = data.expected_teststat(2)
        # a named handle map keyed by quantile leaf; registered under the
        # record's dataset domain, so each entry resolves in the legend as
        # '<leaf>' for a single unnamed record (target=None) and
        # '<dataset>.<leaf>' for a named record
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
                              dataset:Optional[str]=None,
                              index:int=0,
                              draw_header:bool=False):
        # draw one record's statistics box in the right margin and, for a
        # named record, the header labelling the block. The first record's
        # block sits at the 'annotate' / 'header.annotate' positions; each
        # later block drops by the 'record_offsets' annotation offset, unless
        # a record-scoped styles entry places it explicitly
        offset = index * self.get_target_config('record_offsets')['annotation']
        styles = self.get_target_styles('annotate', dataset)
        if offset:
            default_xy = self.get_target_styles('annotate').get('xy')
            if (default_xy is not None) and (styles.get('xy') == default_xy):
                styles['xy'] = (default_xy[0], default_xy[1] - offset)
        self.draw_annotation(ax, data, styles, target=dataset)
        if not draw_header:
            return
        header_domain = self.styles.join(dataset, 'header')
        header_styles = self.get_target_styles('annotate', header_domain)
        if offset:
            default_xy = self.get_target_styles('annotate', 'header').get('xy')
            if (default_xy is not None) and (header_styles.get('xy') == default_xy):
                header_styles['xy'] = (default_xy[0], default_xy[1] - offset)
        ax.annotate(self.get_target_label('header', dataset), **header_styles)

    @staticmethod
    def _paired_targets(slot_left, slot_right, target=None):
        # order the legend target names for the two-column legend: matplotlib
        # fills each column top-to-bottom, so emit the left column then the
        # right column. The resulting grid pairs each -/+ quantile on one row:
        #     q^obs           q^exp
        #     q^exp(-1sigma)  q^exp(+1sigma)
        #     q^exp(-2sigma)  q^exp(+2sigma)
        #     <slot_left>     <slot_right>
        # the quantile leaves take the record's `target` prefix; slot_left /
        # slot_right are already-full registry keys (the distributions, or the
        # linestyle keys in merged mode)
        prefix = f'{target}.' if target else ''
        left_column  = [f'{prefix}observed', f'{prefix}m1sigma', f'{prefix}m2sigma', slot_left]
        right_column = [f'{prefix}expected', f'{prefix}p1sigma', f'{prefix}p2sigma', slot_right]
        return left_column + right_column

    def _linestyle_key(self, target:Optional[str], index:int, label:str) -> Line2D:
        # a proxy line for the legend that maps a record to its quantile-line
        # style (the record's linestyle) in a neutral color
        styles = self._record_quantile_styles(target, index)
        # the line-extent keys of a user 'quantile' entry are axvline
        # arguments, not Line2D properties
        styles.pop('ymin', None)
        styles.pop('ymax', None)
        styles['color'] = self.get_target_color('linestyle_key')
        styles['label'] = label
        return Line2D([], [], **styles)

    def _quantile_colors(self, target:Optional[str]=None) -> dict:
        return {key: self.get_target_color(key, target)
                for key in ('observed', 'expected', '1sigma', '2sigma')}

    def _has_record_override(
        self,
        scope_map: ScopeMap,
        key: str,
        record: Optional[str],
    ) -> bool:
        """Return whether `scope_map` selects a record-specific value."""
        if record is None:
            return False
        for scope, _ in scope_map.iter_resolved_items(
            record,
            domain_suffix=key,
        ):
            return not scope_applies_to(
                scope,
                key,
                separator=scope_map.separator,
            )
        return False

    def _can_merge_quantile_legend(self, datasets:list[Optional[str]]) -> bool:
        # a merged legend shows one shared set of quantile lines plus a
        # linestyle key per record, which is faithful only for exactly two
        # records whose quantile lines match in color per quantile and are
        # told apart by distinct linestyles. Custom styles that recolor one
        # record's quantiles or pin both records to one linestyle break that
        # assumption, so fall back to the full per-record legends
        if len(datasets) != 2:
            return False
        linestyles = [
            self._record_quantile_styles(name, index).get('linestyle')
            for index, name in enumerate(datasets)
        ]
        if len(set(linestyles)) != len(linestyles):
            return False
        first, second = datasets
        return self._quantile_colors(first) == self._quantile_colors(second)

    def _legend_blocks(self, datasets:list[Optional[str]],
                       merge_quantile_legend:bool) -> list[tuple[Optional[str], list[str]]]:
        """The legends of a draw, as (styles domain, legend target keys)
        blocks.

        A single record renders one legend of its quantiles and
        distributions. Two records whose quantile lines merge (see
        :meth:`_can_merge_quantile_legend`) render the shared quantiles with
        one linestyle key per record, and the four distributions below;
        these two shared blocks place through the ``'quantiles.legend'``
        and ``'distributions.legend'`` styles entries. Otherwise each
        record renders its own full legend, placed through its
        ``'<record name>.legend'`` entry."""
        fmt = self.legend_data.format
        if len(datasets) == 1:
            name = datasets[0]
            return [(name, self._paired_targets(
                fmt(name, 'null'), fmt(name, 'alt'), target=name))]
        if merge_quantile_legend and self._can_merge_quantile_legend(datasets):
            for index, name in enumerate(datasets):
                record_label = self.get_target_label(name) or name
                handle = self._linestyle_key(
                    name, index, record_label)
                self.update_legend_handles({'linestyle_key': handle}, domain=name)
            first, second = datasets
            quantile_block = self._paired_targets(
                fmt(first, 'linestyle_key'), fmt(second, 'linestyle_key'),
                target=first)
            distribution_block = [fmt(first, 'null'), fmt(second, 'null'),
                                  fmt(first, 'alt'), fmt(second, 'alt')]
            return [('quantiles', quantile_block),
                    ('distributions', distribution_block)]
        return [(name, self._paired_targets(
            fmt(name, 'null'), fmt(name, 'alt'), target=name))
            for name in datasets]

    def _draw_record_legends(self, ax, blocks):
        # render one legend per block from the named legend_data registry
        # (handles and labels resolve by name, no positional lists). The
        # first block sits at the 'legend' styles anchor; each later block
        # drops by the 'record_offsets' legend offset, unless its styles
        # entry anchors it explicitly. draw_legend installs its result as
        # ax.legend_ (rendered once); every non-final legend is re-added to
        # the axes so it survives the next ax.legend() call
        offset = self.get_target_config('record_offsets')['legend']
        default_bbox = self.get_target_styles('legend').get('bbox_to_anchor')
        previous = None
        for index, (domain, targets) in enumerate(blocks):
            styles = self.get_target_styles('legend', domain)
            # a legend call takes no artist label or color; drop any entry a
            # bare-dataset color_map / label_map mapping overlaid
            styles.pop('label', None)
            styles.pop('color', None)
            if index and (default_bbox is not None) \
                    and (styles.get('bbox_to_anchor') == default_bbox):
                styles['bbox_to_anchor'] = (
                    default_bbox[0], default_bbox[1] - index * offset)
            if previous is not None:
                ax.add_artist(previous)
            previous = self.draw_legend(ax, targets=targets, **styles)

    def draw(self, xlabel:str=r'$%(teststat)s$',
             nbins:int=75, xmax:Optional[float]=None, ymax:float=1e3,
             draw_annotation:bool=True, merge_quantile_legend:bool=True,
             ylabel:str='Normalized Entries / %(binwidth).3f',
             title:Optional[str]=None,
             datasets:Optional[list[str]]=None):
        """
        Draw the test-statistic distributions of the selected records,
        with their quantile lines, legends and statistics boxes.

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
            Whether to draw the fit-statistics boxes in the right margin,
            one per drawn record.
        merge_quantile_legend : bool, default True
            With two records, show the shared quantile lines once, with a
            linestyle key per record. Falls back to full per-record
            legends when the records' quantile styling differs.
        ylabel : str, default ``'Normalized Entries / %(binwidth).3f'``
            Label of the y-axis; a ``%(binwidth)`` placeholder is filled
            with this draw's bin width.
        title : str, optional
            Title of the plot, drawn with the ``title`` styles entry.
        datasets : list of str, optional
            The records to draw, in order; ``None`` (the default) draws
            all of them. Later records stack their legends and stats
            boxes below the first record's; to place a block by hand, set
            its anchor in the styles: ``'<record>.legend'`` for a
            record's legend, ``'quantiles.legend'`` /
            ``'distributions.legend'`` for the two halves of the merged
            legend.

        Returns
        -------
        matplotlib.axes.Axes
        """
        drawn = self.resolve_datasets(datasets)
        records = [(name, self.get_dataset(name, copy=False)) for name in drawn]
        data_max = max(record.max_teststat for _, record in records)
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

        unmapped_positions: list[str] = []
        for index, (name, record) in enumerate(records):
            position = self.POSITION_DOMAIN_FMT.format(index=index + 1)
            # the null / alt distributions, styled under the record's
            # '<dataset>.<key>' domains (bare keys for a single record)
            for key in ('null', 'alt'):
                color = None
                if index and not self._has_record_override(
                    self.color_map,
                    key,
                    name,
                ):
                    # no entry names this record, so its distributions take
                    # the colors of its drawing position
                    if not self._has_record_override(
                        self.color_map,
                        key,
                        position,
                    ):
                        # no entry for the position either: the record would
                        # repeat the base colors, which is worth saying
                        if position not in unmapped_positions:
                            unmapped_positions.append(position)
                    color = self.get_target_color(key, position)
                teststats, weights = record.distribution(key)
                self.draw_distribution(
                    ax,
                    teststats,
                    weights,
                    target=self.color_map.join(name, key),
                    nbins=nbins,
                    xmax=xmax,
                    color=color,
                )
            self.draw_quantiles(ax, record, target=name, index=index)
            if draw_annotation:
                self._draw_stat_annotation(ax, record, dataset=name,
                                           index=index,
                                           draw_header=name is not None)

        if unmapped_positions:
            wanted = ', '.join(f"'{position}.null' / '{position}.alt'"
                               for position in unmapped_positions)
            self.stdout.warning(
                f'No color entries for {wanted}, so these records repeat '
                'the colors of the first; add the entries to color_map to '
                'tell them apart.'
            )

        # every draw call above registers its handles by name in legend_data;
        # the legend blocks select and order them by target name. The
        # two-column legend pairs each -/+ quantile, with the distributions
        # (or the linestyle keys in merged mode) in the fourth / eighth slots.
        blocks = self._legend_blocks(drawn, merge_quantile_legend)

        ymin = ax.get_ylim()[0]

        # draw test statistic distribution from asymptotic approximation
        if (self.asymptotic_mu is not None) and (self.asymptotic_sigma is not None):
            self.draw_asymptotic(ax, xmax, nbins)
            domain, targets = blocks[0]
            blocks[0] = (domain, targets + ['asymptotic.null', 'asymptotic.alt'])

        self.draw_axis_components(ax, xlabel=xlabel, ylabel=ylabel,
                                  xlim=(0, xmax), ylim=(ymin, ymax), title=title)

        # render any framework-registered artists (add_hline, ...) before the legend
        self.finalize()
        self._draw_record_legends(ax, blocks)

        return ax
