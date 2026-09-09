"""Tests for Embedding2DPlot, the 2D embedding scatter plot.

Covers the class-name-keyed legend registry backed by the drawn scatter
artists, user styles overrides landing on the artists, validated draw-time
class selection, the per-class config cascade, the axis frame and the
collision-free copy-override draw sites.
"""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from quickstats.plots import Embedding2DPlot
from tests.helpers import legend_texts


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return {
        "signal": rng.normal(0.0, 1.0, size=(50, 2)),
        "background": rng.normal(2.0, 1.0, size=(60, 2)),
    }


class TestLegendEntries:
    """The legend registry is keyed by class name and backed by the drawn
    scatter artists, so label_map, legend_order and the class selection all
    compose on the class names."""

    @pytest.mark.parametrize('options, draw_kwargs, expected', [
        pytest.param({}, {}, ['signal', 'background'], id='defaults'),
        pytest.param({'label_map': {'signal': 'Signal',
                                    'background': 'Background'}}, {},
                     ['Signal', 'Background'], id='label-map'),
        pytest.param({'label_map': {'signal': 'Signal',
                                    'background': 'Background'}},
                     {'legend_order': ['background', 'signal']},
                     ['Background', 'Signal'], id='legend-order'),
        pytest.param({}, {'legend_order': ['background']}, ['background'],
                     id='legend-order-prunes'),
        pytest.param({'label_map': {'signal': 'Same', 'background': 'Same'}},
                     {}, ['Same', 'Same'], id='duplicate-display-labels'),
        pytest.param({'label_map': {'signal': '_signal'}}, {}, ['background'],
                     id='underscore-hides'),
        pytest.param({}, {'classes': ['background', 'signal']},
                     ['background', 'signal'], id='class-selection'),
        pytest.param({'config': {'draw_legend': False}}, {}, None,
                     id='legend-off'),
    ])
    def test_the_entries_and_their_order(self, data, options, draw_kwargs,
                                         expected):
        """The legend lists one entry per drawn class, in the requested order."""
        ax = Embedding2DPlot(data, **options).draw(**draw_kwargs)
        if expected is None:
            assert ax.get_legend() is None
        else:
            assert legend_texts(ax) == expected

    def test_a_registered_artist_trails_the_classes(self, data):
        plot = Embedding2DPlot(data)
        plot.add_point(0.0, 0.0, name="marker", label="Marker")
        ax = plot.draw()
        assert legend_texts(ax) == ["signal", "background", "Marker"]

    def test_legend_handles_are_the_drawn_scatters(self, data):
        plot = Embedding2DPlot(data)
        ax = plot.draw()
        # the registry holds the drawn artists themselves (no proxies) ...
        assert [plot.get_handle(name) for name in data] == list(ax.collections)
        # ... and the legend swatches carry the drawn artists' styling
        for handle, drawn in zip(ax.get_legend().legend_handles, ax.collections):
            assert type(handle) is type(drawn)
            assert handle.get_alpha() == drawn.get_alpha()
            assert np.array_equal(handle.get_facecolor(), drawn.get_facecolor())

    def test_named_legend_fontsize(self, data):
        # a named matplotlib font size is a valid legend fontsize; the proxy
        # construction used to multiply it and crash
        ax = Embedding2DPlot(
            data, styles={"legend": {"fontsize": "small"}}
        ).draw()
        assert ax.get_legend() is not None


class TestPerClassStyles:
    """User styles land on the artists; per-class entries beat base entries."""

    @pytest.mark.parametrize('options, zorders', [
        pytest.param({}, [2, 3], id='defaults-stack-by-draw-order'),
        pytest.param({'styles': {'scatter': {'zorder': 9}}}, [9, 9],
                     id='base-entry'),
        pytest.param({'styles_map': {'signal': {'scatter': {'zorder': 9}}}},
                     [9, 3], id='styles-map'),
        pytest.param({'styles': {'signal.scatter': {'zorder': 9}}}, [9, 3],
                     id='domain-qualified-key'),
    ])
    def test_the_scatter_zorders(self, data, options, zorders):
        """The three spellings of a per-class override reach the drawn scatters."""
        ax = Embedding2DPlot(data, **options).draw()
        assert [c.get_zorder() for c in ax.collections] == zorders

    def test_a_domain_qualified_size_reaches_one_class(self, data):
        ax = Embedding2DPlot(
            data, styles={"signal.scatter": {"s": 40}}
        ).draw()
        sizes = [c.get_sizes()[0] for c in ax.collections]
        assert sizes == [40, 12]

    @pytest.mark.parametrize('options, first_facecolor', [
        pytest.param({'color_map': {'signal': 'red'}}, (1.0, 0.0, 0.0, 0.5),
                     id='color-map'),
        # 'color' is folded into 'c' (ax.scatter refuses both)
        pytest.param({'styles': {'scatter': {'color': 'red'}}},
                     (1.0, 0.0, 0.0, 0.5), id='styles-color-alias'),
        pytest.param({'color_map': {'signal': 'blue'},
                      'styles': {'scatter': {'color': 'red'}}},
                     (0.0, 0.0, 1.0, 0.5), id='color-map-beats-styles-color'),
    ])
    def test_the_first_class_facecolor(self, data, options, first_facecolor):
        """A color_map entry outranks a styles color alias on the same class."""
        ax = Embedding2DPlot(data, **options).draw()
        assert tuple(ax.collections[0].get_facecolor()[0]) == first_facecolor

    def test_color_map_colors_only_the_mapped_class(self, data):
        ax = Embedding2DPlot(data, color_map={"signal": "red"}).draw()
        signal, background = ax.collections
        assert tuple(signal.get_facecolor()[0]) == (1.0, 0.0, 0.0, 0.5)
        assert tuple(background.get_facecolor()[0]) != (1.0, 0.0, 0.0, 0.5)

    def test_adversarial_scatter_collisions(self, data):
        # every derived/overridden key present in user styles: no TypeError
        Embedding2DPlot(
            data,
            styles={"scatter": {
                "label": "X", "c": "red", "zorder": 5, "marker": "s",
            }},
        ).draw()

    @pytest.mark.parametrize('config, distinct', [
        pytest.param({"use_marker_cycle": True}, True, id='cycle-on'),
        pytest.param({}, False, id='cycle-off'),
    ])
    def test_the_marker_cycle(self, data, config, distinct):
        """The 'use_marker_cycle' config decides whether the classes draw distinct markers."""
        ax = Embedding2DPlot(data, config=config).draw()
        paths = [c.get_paths()[0].vertices.tobytes() for c in ax.collections]
        assert (paths[0] != paths[1]) is distinct

    def test_contour_levels_override_does_not_collide(self, data):
        # with density contours on, a user 'contour' 'levels' must not collide
        ax = Embedding2DPlot(
            data,
            config={"draw_density_contours": True},
            styles={"contour": {"levels": 3}},
        ).draw()
        assert len(ax.collections) == 4


class TestDensityContours:
    """The density contours are switched per class through config_map or
    globally through config."""

    def test_per_class_density_contours(self, data):
        ax = Embedding2DPlot(
            data,
            config_map={"signal": {"draw_density_contours": True}},
        ).draw()
        # two scatter layers plus one contour set for 'signal' only
        assert len(ax.collections) == 3

    def test_the_global_switch_contours_every_class(self, data):
        """The global switch gives every class its own contour set."""
        ax = Embedding2DPlot(
            data, config={"draw_density_contours": True}
        ).draw()
        assert len(ax.collections) == 4


class TestClassSelection:
    """draw(classes=...) is validated against the declared classes."""

    @pytest.mark.parametrize('classes, match', [
        pytest.param(["nope"], "unknown dataset name.*'nope'", id='unknown'),
        pytest.param(["signal", "signal"], "duplicates", id='duplicate'),
    ])
    def test_a_refused_selection(self, data, classes, match):
        """An unknown or repeated class name is refused with a naming diagnostic."""
        with pytest.raises(ValueError, match=match):
            Embedding2DPlot(data).draw(classes=classes)

    def test_a_subset_draws_only_its_classes(self, data):
        """A selection of one class draws that scatter alone."""
        ax = Embedding2DPlot(data).draw(classes=["background"])
        assert len(ax.collections) == 1


class TestAxes:
    """The axis limits, pads, scales and labels reach the frame."""

    def test_the_pads_widen_the_upper_limits(self, data):
        """xpad and ypad are upper-padding shorthands: they raise the upper
        limit and leave the lower one where the data put it."""
        import matplotlib.pyplot as plt
        xs = np.concatenate([points[:, 0] for points in data.values()])
        tight = Embedding2DPlot(data).draw(xpad=0.0, ypad=0.0).get_xlim()
        plt.close('all')
        padded = Embedding2DPlot(data).draw(xpad=0.2, ypad=0.2).get_xlim()
        assert tight[0] <= xs.min() and tight[1] >= xs.max()
        assert padded[0] == tight[0]
        assert padded[1] > tight[1]

    def test_explicit_limits_win(self, data):
        """Explicit limits are taken as given on both axes."""
        ax = Embedding2DPlot(data).draw(xmin=-9.0, xmax=9.0,
                                        ymin=-8.0, ymax=8.0)
        assert ax.get_xlim() == (-9.0, 9.0)
        assert ax.get_ylim() == (-8.0, 8.0)

    def test_the_log_axes_reach_the_frame(self, data):
        """logx and logy set the matching axis scales."""
        ax = Embedding2DPlot(data).draw(logx=True, logy=True)
        assert (ax.get_xscale(), ax.get_yscale()) == ('log', 'log')

    def test_the_axis_labels_default_from_the_signature(self, data):
        """The axis labels default to the embedding dimensions."""
        ax = Embedding2DPlot(data).draw(title='Embedding')
        assert ax.get_xlabel() == 'Dimension 1'
        assert ax.get_ylabel() == 'Dimension 2'
        assert ax.get_title() == 'Embedding'


class TestGridCollision:
    """The grid visibility rides the styles copy, so a user 'visible' entry
    never collides with the draw_grid toggle."""

    def test_a_user_grid_visible_does_not_collide(self, data):
        # matplotlib turns the grid on whenever style kwargs accompany the
        # call, so the entry cannot lower visibility; it must not crash
        plot = Embedding2DPlot(data, styles={'grid': {'visible': True}},
                               config={'draw_grid': True})
        ax = plot.draw()
        assert any(line.get_visible() for line in ax.get_xgridlines())


class TestNoMutation:
    """Repeated draws leave class-level dicts and results stable."""

    def test_a_redraw_leaves_the_class_dicts_and_the_render_stable(self, data):
        """A second draw repeats the first render and leaves the class dicts intact."""
        import copy
        styles_before = copy.deepcopy(Embedding2DPlot.STYLES)
        config_before = copy.deepcopy(Embedding2DPlot.CONFIG)
        plot = Embedding2DPlot(data, styles={"scatter": {"zorder": 7}})
        first = plot.draw()
        labels = legend_texts(first)
        zorders = [c.get_zorder() for c in first.collections]
        second = plot.draw()
        assert legend_texts(second) == labels
        assert [c.get_zorder() for c in second.collections] == zorders
        assert Embedding2DPlot.STYLES == styles_before
        assert Embedding2DPlot.CONFIG == config_before
