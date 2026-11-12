"""Tests for HypoTestInverterPlot's band styling and degenerate results."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
from matplotlib.colors import to_hex

from quickstats.concepts import HypoTestInverterData
from quickstats.plots import HypoTestInverterPlot
from tests.helpers import legend_texts

MU_VALUES = [0.5, 1.0, 1.5, 2.0]


def _container(mu=None, cls=None, with_expected=True):
    """A scan container with prescribed values, the test's ground truth."""
    mu = list(MU_VALUES if mu is None else mu)
    n = len(mu)
    cls = [0.6 / (i + 1) for i in range(n)] if cls is None else list(cls)
    kwargs = dict(
        poi_values=mu, CLs=cls, CLb=[0.5] * n,
        CLsplusb=[value / 2 for value in cls],
        CLs_errors=[0.01] * n, CLb_errors=[0.01] * n,
        CLsplusb_errors=[0.01] * n,
    )
    if with_expected:
        medians = [0.5 / (i + 1) for i in range(n)]
        kwargs['expected_poi_values'] = mu
        kwargs['expected_CLs_quantiles'] = {
            -2: [m * 0.4 for m in medians], -1: [m * 0.7 for m in medians],
            0: medians, 1: [m * 1.4 for m in medians],
            2: [m * 1.9 for m in medians],
        }
    return HypoTestInverterData(**kwargs)


def _make_plot(**kwargs):
    return HypoTestInverterPlot(_container(), **kwargs)


def _bands(ax):
    """The sigma bands: the collections carrying a face, 2 sigma first."""
    return [c for c in ax.collections if len(c.get_facecolor())]


@pytest.fixture
def result():
    return _container(mu=np.linspace(0.5, 2.0, 4),
                      cls=np.linspace(0.5, 0.05, 4))


def cl_line(ax):
    # the threshold line is the only horizontal two-point line on the axes
    for line in ax.lines:
        ydata = np.asarray(line.get_ydata())
        if ydata.size == 2 and ydata[0] == ydata[1]:
            return line
    raise AssertionError('no CL threshold line found')


class TestPlotIntake:
    """The plot takes the container or the native result, reading the
    native one through from_result at intake."""

    def test_both_intakes_hold_the_same_scan(self):
        from tests.test_hypotest_inverter_data import make_result
        result = make_result()
        from_native = HypoTestInverterPlot(result)
        from_container = HypoTestInverterPlot(
            HypoTestInverterData.from_result(make_result()))
        assert from_native.data == from_container.data


class TestSigmaBandStyles:
    """The band draw sites resolve against their targets, so the domain
    cascade and the color/label maps reach them."""

    def test_default_band_colors_and_labels(self):
        ax = _make_plot().draw()
        bands = _bands(ax)
        assert [to_hex(band.get_facecolor()[0]) for band in bands] == \
            ['#fdc536', '#4ad9d9']
        assert [band.get_label() for band in bands] == \
            [r'Expected CLs $\pm 2\sigma$', r'Expected CLs $\pm 1\sigma$']

    def test_domain_qualified_band_styles_resolve(self):
        plot = _make_plot(styles={'2sigma.fill_between': {'hatch': '//'},
                                  '1sigma.fill_between': {'alpha': 0.3}})
        bands = _bands(plot.draw())
        assert bands[0].get_hatch() == '//'
        assert bands[1].get_alpha() == 0.3
        # the sibling band keeps its own entry
        assert bands[1].get_hatch() is None
        assert bands[0].get_alpha() is None

    def test_band_color_map_still_resolves(self):
        plot = _make_plot(color_map={'2sigma': 'red'})
        bands = _bands(plot.draw())
        assert to_hex(bands[0].get_facecolor()[0]) == '#ff0000'
        assert to_hex(bands[1].get_facecolor()[0]) == '#4ad9d9'

    @pytest.mark.parametrize('nsig, expected', [
        pytest.param(2, [r'Expected CLs $\pm 2\sigma$',
                         r'Expected CLs $\pm 1\sigma$'], id='two'),
        pytest.param(1, [r'Expected CLs $\pm 1\sigma$'], id='one'),
        pytest.param(0, [], id='none'),
    ])
    def test_nsig_selects_the_drawn_bands(self, nsig, expected):
        ax = _make_plot().draw(nsig=nsig)
        assert [band.get_label() for band in _bands(ax)] == expected

    @pytest.mark.parametrize('nsig', [-1, 3])
    def test_an_out_of_range_nsig_is_refused(self, nsig):
        with pytest.raises(ValueError, match='nsig must be between 0 and 2'):
            _make_plot().draw(nsig=nsig)


class TestExpectedDistributionMissing:
    """A result whose scan points carry no expected p-value distribution
    (e.g. computed without stored toys) draws the observed curves alone."""

    def test_draw_skips_the_expected_bands(self):
        data = _container(mu=np.linspace(0, 2, 5),
                          cls=np.linspace(0.5, 0.01, 5),
                          with_expected=False)
        ax = HypoTestInverterPlot(data).draw()
        labels = legend_texts(ax)
        assert 'Observed CLs' in labels
        assert not any('Expected' in label for label in labels)


class TestDrawToggles:

    @pytest.mark.parametrize('draw_kwargs, expected', [
        pytest.param({}, ['Observed CLs', 'Observed CLb', 'Observed CLs+b',
                          'Expected CLs Median',
                          r'Expected CLs $\pm 1\sigma$',
                          r'Expected CLs $\pm 2\sigma$'], id='defaults'),
        pytest.param({'draw_CLb': False, 'draw_CLsplusb': False},
                     ['Observed CLs', 'Expected CLs Median',
                      r'Expected CLs $\pm 1\sigma$',
                      r'Expected CLs $\pm 2\sigma$'], id='cls-only'),
        pytest.param({'draw_observed': False},
                     ['Expected CLs Median',
                      r'Expected CLs $\pm 1\sigma$',
                      r'Expected CLs $\pm 2\sigma$'], id='no-observed'),
    ])
    def test_the_legend_lists_the_drawn_curves(self, result, draw_kwargs,
                                               expected):
        ax = HypoTestInverterPlot(result).draw(**draw_kwargs)
        assert legend_texts(ax) == expected

    def test_legend_order_overrides_the_class_order(self, result):
        ax = HypoTestInverterPlot(result).draw(legend_order=['1sigma', 'CLs'])
        assert legend_texts(ax) == [r'Expected CLs $\pm 1\sigma$',
                                    'Observed CLs']

    def test_draw_cl_off_removes_the_threshold_line(self, result):
        ax = HypoTestInverterPlot(result).draw(draw_CL=False)
        with pytest.raises(AssertionError, match='no CL threshold line'):
            cl_line(ax)


class TestDeclaredDefaults:
    """The axis labels and limits come from the draw signature and the scan
    range; the draw parameters override them."""

    @pytest.mark.parametrize('draw_kwargs, xlabel, ylabel, xlim, ylim', [
        pytest.param({}, r'$\mu$', 'p value', (0.5, 2.0), (-0.01, 0.55),
                     id='declared-defaults'),
        pytest.param({'xlabel': 'mu', 'ylabel': 'pv', 'xmin': 0.0,
                      'xmax': 3.0, 'ymin': -0.05, 'ymax': 1.0},
                     'mu', 'pv', (0.0, 3.0), (-0.05, 1.0), id='overridden'),
    ])
    def test_the_axis_labels_and_limits(self, result, draw_kwargs, xlabel,
                                        ylabel, xlim, ylim):
        ax = HypoTestInverterPlot(result).draw(**draw_kwargs)
        assert ax.get_xlabel() == xlabel
        assert ax.get_ylabel() == ylabel
        assert ax.get_xlim() == xlim
        assert ax.get_ylim() == ylim


def _threshold_set_after_construction(result):
    plot = HypoTestInverterPlot(result)
    plot.config['cl_threshold'] = 0.1
    return plot


class TestCLLine:

    @pytest.mark.parametrize('build, y, color, linewidth', [
        pytest.param(lambda result: HypoTestInverterPlot(result),
                     0.05, 'r', 1, id='class-defaults'),
        pytest.param(
            lambda result: HypoTestInverterPlot(
                result, styles={'cl_line': {'color': 'blue',
                                            'linewidth': 2}}),
            0.05, 'blue', 2, id='styles-entry'),
        pytest.param(
            lambda result: HypoTestInverterPlot(
                result, config={'cl_threshold': 0.1}),
            0.1, 'r', 1, id='config-threshold'),
        # the option is read at draw time, so an assignment made after
        # construction reaches the line too
        pytest.param(_threshold_set_after_construction, 0.1, 'r', 1,
                     id='runtime-config-threshold'),
    ])
    def test_the_threshold_line(self, result, build, y, color, linewidth):
        line = cl_line(build(result).draw())
        assert line.get_ydata()[0] == pytest.approx(y)
        assert line.get_color() == color
        assert line.get_linewidth() == linewidth
        # unset keys keep the class defaults
        assert line.get_linestyle() == '-'


class TestAxisRange:
    """The scanned mu range widens to show an added artist; the y range and
    limits the caller passes are kept."""

    def test_an_added_artist_widens_the_scanned_range_only(self):
        plot = _make_plot()
        plot.add_vline(4)
        plot.add_hline(5)
        ax = plot.draw()
        assert ax.get_xlim()[0] == 0.5
        assert ax.get_xlim()[1] > 4
        assert ax.get_ylim() == (-0.01, 0.55)

    def test_the_caller_limits_are_kept(self):
        plot = _make_plot()
        plot.add_hline(5)
        plot.add_point(4, 0.3)
        ax = plot.draw(xmax=3, ymax=0.3)
        assert ax.get_xlim() == (0.5, 3)
        assert ax.get_ylim() == (-0.01, 0.3)
