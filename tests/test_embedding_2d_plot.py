"""Tests for Embedding2DPlot, the 2D embedding scatter plot.

Covers the modernized surface: the class-name-keyed legend registry backed by
the drawn scatter artists (no proxy handles), naming-atom validation of class
names, user styles overrides landing on the artists (zorder in particular),
validated draw-time class selection, per-class config cascade, and the
collision-free copy-override draw sites.
"""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

from quickstats.plots import Embedding2DPlot


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return {
        "signal": rng.normal(0.0, 1.0, size=(50, 2)),
        "background": rng.normal(2.0, 1.0, size=(60, 2)),
    }


@pytest.fixture(autouse=True)
def _close():
    yield
    import matplotlib.pyplot as plt
    plt.close('all')


def _legend_labels(ax):
    legend = ax.get_legend()
    return [text.get_text() for text in legend.get_texts()] if legend else []


class TestLabelMap:
    """A real label_map must not collide with the scatter label kwarg, and the
    sibling zorder / contour-levels splats must not collide either."""

    def test_draw_with_label_map_does_not_crash(self, data):
        ax = Embedding2DPlot(
            data,
            label_map={"signal": "Signal", "background": "Background"},
        ).draw()
        labels = _legend_labels(ax)
        assert "Signal" in labels
        assert "Background" in labels

    def test_default_draw_labels_are_the_class_names(self, data):
        ax = Embedding2DPlot(data).draw()
        assert _legend_labels(ax) == ["signal", "background"]

    def test_scatter_zorder_override_does_not_collide(self, data):
        # a user 'scatter' styles entry carrying zorder must not collide with the
        # per-class z-order previously passed as a literal
        Embedding2DPlot(data, styles={"scatter": {"zorder": 9}}).draw()

    def test_contour_levels_override_does_not_collide(self, data):
        # with density contours on, a user 'contour' 'levels' must not collide
        Embedding2DPlot(
            data,
            config={"draw_density_contours": True},
            styles={"contour": {"levels": 3}},
        ).draw()


class TestLegendRegistry:
    """The legend registry is keyed by class name and backed by the drawn
    scatter artists, so legend_order composes with label_map and duplicate
    display labels keep their entries."""

    def test_legend_order_with_label_map(self, data):
        ax = Embedding2DPlot(
            data,
            label_map={"signal": "Signal", "background": "Background"},
        ).draw(legend_order=["background", "signal"])
        assert _legend_labels(ax) == ["Background", "Signal"]

    def test_legend_order_prunes(self, data):
        ax = Embedding2DPlot(data).draw(legend_order=["background"])
        assert _legend_labels(ax) == ["background"]

    def test_duplicate_display_labels_keep_both_entries(self, data):
        ax = Embedding2DPlot(
            data,
            label_map={"signal": "Same", "background": "Same"},
        ).draw()
        assert _legend_labels(ax) == ["Same", "Same"]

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

    def test_underscore_label_hides_entry(self, data):
        ax = Embedding2DPlot(data, label_map={"signal": "_signal"}).draw()
        assert _legend_labels(ax) == ["background"]

    def test_registered_artist_reaches_legend(self, data):
        plot = Embedding2DPlot(data)
        plot.add_point(0.0, 0.0, name="marker", label="Marker")
        ax = plot.draw()
        assert _legend_labels(ax) == ["signal", "background", "Marker"]

    def test_draw_legend_config_off(self, data):
        ax = Embedding2DPlot(data, config={"draw_legend": False}).draw()
        assert ax.get_legend() is None


class TestStyleOverrides:
    """User styles land on the artists; per-class entries beat base entries."""

    def test_default_zorders_stack_by_draw_order(self, data):
        ax = Embedding2DPlot(data).draw()
        assert [c.get_zorder() for c in ax.collections] == [2, 3]

    def test_scatter_zorder_base_override_lands(self, data):
        ax = Embedding2DPlot(data, styles={"scatter": {"zorder": 9}}).draw()
        assert [c.get_zorder() for c in ax.collections] == [9, 9]

    def test_scatter_zorder_per_class_override_lands(self, data):
        ax = Embedding2DPlot(
            data, styles_map={"signal": {"scatter": {"zorder": 9}}}
        ).draw()
        assert [c.get_zorder() for c in ax.collections] == [9, 3]

    def test_domain_qualified_styles_key(self, data):
        ax = Embedding2DPlot(
            data, styles={"signal.scatter": {"s": 40}}
        ).draw()
        sizes = [c.get_sizes()[0] for c in ax.collections]
        assert sizes == [40, 12]

    def test_color_map_colors_only_the_mapped_class(self, data):
        ax = Embedding2DPlot(data, color_map={"signal": "red"}).draw()
        signal, background = ax.collections
        assert tuple(signal.get_facecolor()[0]) == (1.0, 0.0, 0.0, 0.5)
        assert tuple(background.get_facecolor()[0]) != (1.0, 0.0, 0.0, 0.5)

    def test_styles_color_alias_lands(self, data):
        # 'color' is folded into 'c' (ax.scatter refuses both)
        ax = Embedding2DPlot(
            data, styles={"scatter": {"color": "red"}}
        ).draw()
        assert tuple(ax.collections[0].get_facecolor()[0]) == (1.0, 0.0, 0.0, 0.5)

    def test_color_map_beats_styles_color(self, data):
        ax = Embedding2DPlot(
            data,
            color_map={"signal": "blue"},
            styles={"scatter": {"color": "red"}},
        ).draw()
        assert tuple(ax.collections[0].get_facecolor()[0]) == (0.0, 0.0, 1.0, 0.5)

    def test_adversarial_scatter_collisions(self, data):
        # every derived/overridden key present in user styles: no TypeError
        Embedding2DPlot(
            data,
            styles={"scatter": {
                "label": "X", "c": "red", "zorder": 5, "marker": "s",
            }},
        ).draw()

    def test_marker_cycle_assigns_distinct_markers(self, data):
        ax = Embedding2DPlot(data, config={"use_marker_cycle": True}).draw()
        paths = [c.get_paths()[0].vertices.tobytes() for c in ax.collections]
        assert paths[0] != paths[1]

    def test_default_markers_identical(self, data):
        ax = Embedding2DPlot(data).draw()
        paths = [c.get_paths()[0].vertices.tobytes() for c in ax.collections]
        assert paths[0] == paths[1]


class TestNamingAtoms:
    """Class names are naming atoms: a grammar character is refused at
    construction instead of silently stealing another class's map entries."""

    def test_dotted_class_name_rejected(self, data):
        data["alt.signal"] = np.zeros((5, 2))
        with pytest.raises(ValueError, match="scope separator"):
            Embedding2DPlot(data)

    def test_wildcard_class_name_rejected(self, data):
        data["sig*"] = np.zeros((5, 2))
        with pytest.raises(ValueError, match="wildcard"):
            Embedding2DPlot(data)


class TestClassSelection:
    """draw(classes=...) is validated against the declared classes."""

    def test_unknown_class_raises_with_known_names(self, data):
        with pytest.raises(ValueError, match="unknown dataset name.*'nope'"):
            Embedding2DPlot(data).draw(classes=["nope"])

    def test_duplicate_selection_rejected(self, data):
        with pytest.raises(ValueError, match="duplicates"):
            Embedding2DPlot(data).draw(classes=["signal", "signal"])

    def test_subset_and_order(self, data):
        ax = Embedding2DPlot(data).draw(
            classes=["background", "signal"]
        )
        assert _legend_labels(ax) == ["background", "signal"]
        assert len(ax.collections) == 2


class TestConfigMap:
    """The per-class config options cascade through config_map."""

    def test_per_class_density_contours(self, data):
        ax = Embedding2DPlot(
            data,
            config_map={"signal": {"draw_density_contours": True}},
        ).draw()
        # two scatter layers plus one contour set for 'signal' only
        assert len(ax.collections) == 3


class TestNoMutation:
    """Repeated draws leave class-level dicts and results stable."""

    def test_class_dicts_unchanged_after_draws(self, data):
        import copy
        styles_before = copy.deepcopy(Embedding2DPlot.STYLES)
        config_before = copy.deepcopy(Embedding2DPlot.CONFIG)
        plot = Embedding2DPlot(data, styles={"scatter": {"zorder": 7}})
        plot.draw()
        plot.draw()
        assert Embedding2DPlot.STYLES == styles_before
        assert Embedding2DPlot.CONFIG == config_before

    def test_second_draw_stable(self, data):
        plot = Embedding2DPlot(data)
        ax1 = plot.draw()
        labels1 = _legend_labels(ax1)
        zorders1 = [c.get_zorder() for c in ax1.collections]
        ax2 = plot.draw()
        assert _legend_labels(ax2) == labels1
        assert [c.get_zorder() for c in ax2.collections] == zorders1

class TestReload:
    """load_data replaces the class data: the previous names release from the
    naming ledger, and a refused load leaves everything untouched."""

    @staticmethod
    def _points(seed):
        return np.random.default_rng(seed).normal(0.0, 1.0, size=(20, 2))

    def test_reload_releases_the_previous_class_names(self):
        plot = Embedding2DPlot({'sig': self._points(0), 'bkg': self._points(1)})
        plot.load_data({'other': self._points(2)})
        roles = plot._name_roles
        assert 'other' in roles
        assert 'sig' not in roles and 'bkg' not in roles
        assert list(plot.data) == ['other']

    def test_refused_reload_leaves_the_plot_pristine(self):
        plot = Embedding2DPlot({'sig': self._points(0)})
        with pytest.raises(ValueError):
            plot.load_data({'a.b': self._points(1)})
        assert 'sig' in plot._name_roles
        assert list(plot.data) == ['sig']
        plot.draw()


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
