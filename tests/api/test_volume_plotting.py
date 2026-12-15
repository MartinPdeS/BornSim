from bornsim.medium.random_medium import WhittleMaternMedium
from bornsim import Grid
import unicodedata
import numpy as np
import pytest
from bornsim import Sphere, StructuredMedium, Volume
from bornsim.units import ureg


def sample():
    return WhittleMaternMedium(
        background_refractive_index=1.33,
        refractive_index_std=0.01,
        correlation_length=1e-07 * ureg.meter,
        smoothness=1.5,
    ).to_volume(
        seed=42,
        grid=Grid(
            shape=(3, 4, 5),
            spacing=4e-08 * ureg.meter,
        ),
    )


@pytest.mark.parametrize("normal, dimension", [("x", 0), ("y", 1), ("z", 2)])
def test_matplotlib_slice_orientation_extents_and_units(normal, dimension):
    volume = Volume(
        delta_refractive_index=np.arange(24).reshape(2, 3, 4) / 1000,
        background_refractive_index=1.33,
        grid=Grid(
            shape=np.shape(np.arange(24).reshape(2, 3, 4) / 1000),
            spacing=4e-08 * ureg.meter,
        ),
    )

    figure = volume.plot_slice(
        normal=normal,
        index=0,
        field="permittivity",
        length_unit="micrometer",
    )

    axis = figure.axes[0]

    image = axis.images[0]

    expected = (
        volume.background_refractive_index**2 + 2 * volume.background_refractive_index * volume.delta_refractive_index
    )

    np.testing.assert_array_equal(image.get_array(), np.take(expected, 0, axis=dimension).T)

    horizontal, vertical = [i for i in range(3) if i != dimension]

    half_width = volume.delta_refractive_index.shape[horizontal] * 0.04 / 2

    half_height = volume.delta_refractive_index.shape[vertical] * 0.04 / 2

    np.testing.assert_allclose(image.get_extent(), [-half_width, half_width, -half_height, half_height])

    assert unicodedata.normalize("NFKC", axis.get_xlabel()) == f"{'xyz'[horizontal]} (μm)"

    assert unicodedata.normalize("NFKC", axis.get_ylabel()) == f"{'xyz'[vertical]} (μm)"

    assert image.get_clim() == (expected.min(), expected.max())


def test_even_grid_slice_title_and_symmetric_contrast_scale():
    volume = Volume(
        delta_refractive_index=np.arange(24).reshape(2, 3, 4) / 1000,
        background_refractive_index=1.33,
        grid=Grid(
            shape=np.shape(np.arange(24).reshape(2, 3, 4) / 1000),
            spacing=2e-08 * ureg.meter,
        ),
    )

    figure = volume.plot_slice(field="delta_refractive_index")

    axis = figure.axes[0]

    assert "z = +10 nm" in axis.get_title()

    assert axis.images[0].get_clim() == (-0.023, 0.023)


def test_two_dimensional_and_plotly_views_share_color_limits():
    volume = sample()

    slice_figure = volume.plot_slice(field="delta_refractive_index")

    volume_figure = volume.plot_3d(
        backend="plotly",
        field="delta_refractive_index",
    )

    assert slice_figure.axes[0].images[0].get_clim() == (
        volume_figure.data[0].cmin,
        volume_figure.data[0].cmax,
    )


@pytest.mark.parametrize(
    "settings", [{"normal": "q"}, {"index": -1}, {"index": True}, {"field": "bad"}, {"length_unit": "second"}]
)
def test_invalid_matplotlib_slice_settings(settings):
    with pytest.raises(ValueError):
        sample().plot_slice(**settings)


@pytest.mark.parametrize("mode, trace_type", [("volume", "volume"), ("isosurface", "isosurface")])
def test_explicit_plotly_values_coordinates_units_and_levels(mode, trace_type):
    volume = sample()

    before = volume.delta_refractive_index.copy()

    figure = volume.plot_3d(
        backend="plotly",
        mode=mode,
        field="permittivity",
        length_unit="micrometer",
        surface_count=5,
    )

    trace = figure.data[0]

    assert trace.type == trace_type
    html = figure.to_html(include_plotlyjs=False, post_script="console.log('ready')")
    assert html.count("plot.on('plotly_relayout', scheduleDepth)") == 1
    assert "console.log('ready')" in html

    np.testing.assert_allclose(trace.x, volume.positions[..., 0].ravel() * 1000000.0)

    np.testing.assert_allclose(trace.y, volume.positions[..., 1].ravel() * 1000000.0)

    np.testing.assert_allclose(trace.z, volume.positions[..., 2].ravel() * 1000000.0)

    expected = (
        volume.background_refractive_index**2 + 2 * volume.background_refractive_index * volume.delta_refractive_index
    )

    np.testing.assert_array_equal(trace.value, expected.ravel())

    assert trace.surface.count == 5

    assert trace.isomin == expected.min()

    assert trace.isomax == expected.max()

    density_slider = figure.layout.sliders[0]

    assert density_slider.steps[density_slider.active].args == ({"surface.count": 5}, (0,))

    assert trace.opacity == (0.12 if mode == "volume" else 0.5)

    assert figure.layout.scene.xaxis.title.text == "x (micrometer)"

    assert figure.layout.scene.aspectmode == "data"

    np.testing.assert_array_equal(volume.delta_refractive_index, before)


def test_increasing_volume_opacity_preserves_absolute_refractive_index_and_sample():
    volume = Volume(
        delta_refractive_index=np.linspace(-0.02, 0.03, 24).reshape(2, 3, 4),
        background_refractive_index=1.33,
        grid=Grid(
            shape=np.shape(np.linspace(-0.02, 0.03, 24).reshape(2, 3, 4)),
            spacing=4e-08 * ureg.meter,
        ),
    )

    original = volume.delta_refractive_index.copy()

    figure = volume.plot_3d(
        backend="plotly",
        mode="volume",
        field="refractive_index",
        opacity=0.2,
        opacity_scale="increasing",
    )

    trace = figure.data[0]

    np.testing.assert_array_equal(trace.value, (1.33 + original).ravel())

    np.testing.assert_array_equal(volume.delta_refractive_index, original)

    assert "scheduleDepth" not in figure.to_html(include_plotlyjs=False)
    np.testing.assert_allclose(trace.opacityscale, [[0, 0], [1, 1]])

    assert trace.opacity == 0.2

    opacity_slider = figure.layout.sliders[1]

    assert opacity_slider.steps[opacity_slider.active].args == ({"opacity": 0.2}, (0,))

    assert trace.colorbar.title.text == "Refractive index n"


@pytest.mark.parametrize(
    "settings",
    [
        {"opacity_scale": "unknown"},
        {"backend": "plotly", "mode": "isosurface", "opacity_scale": "increasing"},
    ],
)
def test_opacity_scale_requires_a_plotly_volume(settings):
    with pytest.raises(ValueError, match="opacity_scale"):
        volume = sample()

        volume.plot_3d(**settings)


@pytest.mark.parametrize("opacity_scale", ["uniform", "increasing"])
def test_uniform_medium_uses_plotly_volume_without_slice_fallback(opacity_scale):
    volume = Volume(
        delta_refractive_index=np.zeros((2, 3, 4)),
        background_refractive_index=1.33,
        grid=Grid(
            shape=np.shape(np.zeros((2, 3, 4))),
            spacing=5e-08 * ureg.meter,
        ),
    )

    figure = volume.plot_3d(
        backend="plotly",
        opacity_scale=opacity_scale,
    )

    assert len(figure.data) == 1

    trace = figure.data[0]

    assert trace.type == "volume"

    assert "uniform field" in figure.layout.title.text

    assert trace.isomin < 0 < trace.isomax

    assert trace.colorbar.tickvals == (0.0,)

    assert "δn=%{value:.5g}" in trace.hovertemplate


def test_uniform_medium_rejects_plotly_isosurface():
    volume = Volume(
        delta_refractive_index=np.zeros((2, 3, 4)),
        background_refractive_index=1.33,
        grid=Grid(
            shape=np.shape(np.zeros((2, 3, 4))),
            spacing=5e-08 * ureg.meter,
        ),
    )

    with pytest.raises(ValueError, match="uniform field"):
        volume.plot_3d(
            backend="plotly",
            mode="isosurface",
        )


def test_structured_medium_and_html_export(tmp_path):
    volume = StructuredMedium(
        regions=[
            Sphere(
                radius=7e-08 * ureg.meter,
                refractive_index=1.34,
            )
        ],
        background_refractive_index=1.33,
    ).to_volume(
        grid=Grid(
            shape=(8, 8, 8),
            spacing=2.5e-08 * ureg.meter,
        )
    )

    figure = volume.plot_3d(
        backend="plotly",
        mode="isosurface",
    )

    assert np.max(figure.data[0].value) == pytest.approx(0.01)

    path = tmp_path / "medium.html"

    figure.write_html(path, include_plotlyjs=True)

    assert "Plotly.newPlot" in path.read_text()


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "invalid"},
        {"field": "invalid"},
        {"length_unit": "second"},
        {"length_unit": "not_a_unit"},
        {"surface_count": 0},
        {"surface_count": True},
        {"opacity": -0.01},
        {"opacity": np.nan},
        {"opacity": 2},
        {"opacity": [0.1]},
        {"mode": "slices"},
    ],
)
def test_invalid_visualization_settings(settings):
    with pytest.raises(ValueError):
        sample().plot_3d(
            backend="plotly",
            **settings,
        )


def test_default_3d_medium_is_plotly():
    """The default renderer retains the material samples and physical aspect."""

    volume = sample()

    figure = volume.plot_3d()

    assert figure.data[0].type == "volume"

    np.testing.assert_array_equal(figure.data[0].value, volume.delta_refractive_index.ravel())

    assert figure.layout.scene.aspectmode == "data"


@pytest.mark.parametrize(
    "settings",
    [
        {"backend": "bad"},
        {"backend": "matplotlib", "mode": "volume"},
        {"backend": "matplotlib", "mode": "isosurface"},
        {"backend": "matplotlib", "mode": "slices"},
        {"backend": "plotly", "mode": "voxels"},
        {"backend": "plotly", "mode": "slices"},
    ],
)
def test_backend_mode_contract_is_explicit(settings):
    with pytest.raises(ValueError):
        sample().plot_3d(**settings)


def test_plot_3d_no_longer_accepts_slice_indices():
    with pytest.raises(TypeError, match="slice_indices"):
        sample().plot_3d(slice_indices=(0, 0, 0))


def test_closed_voxel_faces_and_outline_follow_opacity() -> None:
    """Check a single resolved voxel at two nanometer spacing."""
    grid = Grid(
        shape=(3, 5, 3),
        spacing=2 * ureg.nanometer,
    )
    sphere = Sphere(
        centre=(0, 2, 0) * ureg.nanometer,
        radius=0.8 * ureg.nanometer,
        refractive_index=1.42,
    )
    medium = StructuredMedium()
    medium.add_background(refractive_index=1.33)
    medium.add_structures(sphere)
    volume = medium.to_volume(grid=grid)
    figure = volume.plot_3d(
        field="refractive_index",
        opacity=1,
    )
    contours, outline, solid = figure.data
    assert contours.visible is False
    assert solid.visible and solid.flatshading and solid.opacity == 1
    assert len(solid.i) == 12
    np.testing.assert_allclose(solid.intensity, 1.42)
    assert np.isnan(outline.x).sum() == 12
    for coordinates, center in zip((outline.x, outline.y, outline.z), (0, 2, 0), strict=True):
        assert np.nanmin(coordinates) == pytest.approx(center - 1)
        assert np.nanmax(coordinates) == pytest.approx(center + 1)

    slider = figure.layout.sliders[1]
    assert list(slider.steps[-1].args[0]["visible"]) == [False, True, True]
    assert list(slider.steps[0].args[0]["opacity"]) == [0, 0, 1]
    hidden = volume.plot_3d(opacity=0)
    assert hidden.data[0].opacity == hidden.data[1].opacity == 0
    assert not hidden.data[2].visible
