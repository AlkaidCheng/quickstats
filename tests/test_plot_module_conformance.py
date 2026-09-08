"""Module-wide conformance checks of the plotting classes.

Each test scans every class exported by ``quickstats.plots`` for a
convention the module as a whole must keep.
"""
import pytest


class TestTemplateTypeHierarchy:
    """The template's type scale, inherited by every plot class."""

    @staticmethod
    def _template():
        import quickstats.plots.template_styles as template_styles
        return template_styles.get('default')

    @pytest.mark.parametrize('axis_label', ['xlabel', 'ylabel'])
    def test_title_outranks_the_axis_labels(self, axis_label):
        template = self._template()
        assert (template['title']['fontsize']
                > template[axis_label]['fontsize'])

    def test_no_class_pins_a_title_below_its_axis_label(self):
        # a class-level 'title' shadows the template, so a pin that repeats
        # an older default would reintroduce the inversion for that class
        import quickstats.plots as plots
        template = self._template()
        offenders = []
        for name in dir(plots):
            cls = getattr(plots, name)
            styles = getattr(cls, 'STYLES', None)
            if not isinstance(styles, dict):
                continue
            title = {**template['title'], **styles.get('title', {})}
            xlabel = {**template['xlabel'], **styles.get('xlabel', {})}
            if title['fontsize'] <= xlabel['fontsize']:
                offenders.append(name)
        assert not offenders


class TestLegendBorderKeyIsUnified:
    """No class may reintroduce a private spelling of the shared key."""

    @staticmethod
    def _plot_classes():
        import quickstats.plots as plots
        return [getattr(plots, n) for n in dir(plots)
                if isinstance(getattr(getattr(plots, n), 'CONFIG', None), dict)]

    @pytest.mark.parametrize('retired', ['fill_polygon_border', 'box_legend_border',
                                        'box_legend_handle'])
    def test_no_class_declares_a_retired_name(self, retired):
        offenders = [c.__name__ for c in self._plot_classes() if retired in c.CONFIG]
        assert not offenders

    def test_border_setters_use_the_shared_key(self):
        # the classes that want a bordered legend say so through the one key
        from quickstats.plots import HypoTestInverterPlot, UpperLimit1DPlot
        from quickstats.plots.upper_limit_benchmark_plot import UpperLimitBenchmarkPlot
        for cls in (UpperLimit1DPlot, HypoTestInverterPlot, UpperLimitBenchmarkPlot):
            assert cls.CONFIG['polygon_legend_border'] is True

    def test_handle_setters_use_the_shared_key(self):
        # the classes that want a line swatch say so through the one key
        from quickstats.plots import BumpHunt1DPlot, HistogramPlot
        from quickstats.plots.variable_distribution_plot import VariableDistributionPlot
        assert HistogramPlot.CONFIG['polygon_legend_handle'] == 'box'
        for cls in (VariableDistributionPlot, BumpHunt1DPlot):
            assert cls.CONFIG['polygon_legend_handle'] == 'line'
