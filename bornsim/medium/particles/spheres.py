"""Seeded collections of identical, nonoverlapping spheres."""

from dataclasses import dataclass
from typing import TYPE_CHECKING
import numpy as np
from ..base import Medium
from ...grid import Grid
from ...units import NoUnit, Quantity, Scalar, validate_annotation, validate_quantity

if TYPE_CHECKING:
    from ...volume import Volume


@dataclass(frozen=True, kw_only=True)
class RandomSphereMedium(Medium):
    """Place a fixed number of identical spheres by sequential rejection sampling.

    Centres are proposed uniformly inside the grid box, inset by the radius so
    entire spheres remain inside. Proposals overlapping an accepted sphere are
    rejected. This defines a sequential placement distribution, rather than an
    equilibrium hard-sphere distribution. Dense configurations may fail to fit
    within ``max_placement_attempts``; failure raises instead of returning fewer
    spheres. Voxelization samples material at voxel centres, so an unresolved
    sphere can occupy no voxels.

    Both refractive indices are required plain numbers. Radius requires scalar
    length units. Each realization records its medium and generation seed.
    """

    background_refractive_index: float
    sphere_refractive_index: float
    radius: Quantity
    sphere_count: int
    max_placement_attempts: int = 10000

    def __post_init__(self) -> None:
        validate_quantity(
            self.radius,
            unit="meter",
            name="radius",
            scalar=True,
        )

        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("radius must be finite and positive.")

        for name in ("background_refractive_index", "sphere_refractive_index"):
            refractive_index = getattr(self, name)

            validate_annotation(
                refractive_index,
                annotation=NoUnit[Scalar],
                name=name,
            )

            refractive_index = float(refractive_index)

            if not np.isfinite(refractive_index) or refractive_index <= 0:
                raise ValueError(f"{name} must be finite and positive.")

        if 2 * self.sphere_refractive_index <= self.background_refractive_index:
            raise ValueError("sphere_refractive_index gives nonpositive linearized permittivity.")

        if (
            isinstance(self.sphere_count, bool)
            or not isinstance(self.sphere_count, (int, np.integer))
            or not 1 <= self.sphere_count <= 2**31 - 1
        ):
            raise ValueError("sphere_count must be an integer between 1 and 2147483647.")

        if (
            isinstance(self.max_placement_attempts, bool)
            or not isinstance(self.max_placement_attempts, (int, np.integer))
            or not self.sphere_count <= self.max_placement_attempts <= 2**31 - 1
        ):
            raise ValueError("max_placement_attempts must be an integer between sphere_count and 2147483647.")

    @property
    def is_random(self) -> bool:
        """Whether this medium generates seeded random placements.

        Returns
        -------
        bool
            Always True for a random sphere collection.
        """
        return True

    @property
    def metadata(self) -> dict[str, object]:
        """Return the sphere placement settings for provenance.

        Returns
        -------
        dict of str to object
            Refractive indices, radius in metres, count, and placement policy.
        """
        return {
            **super().metadata,
            "model": "random_spheres",
            "sphere_refractive_index": self.sphere_refractive_index,
            "radius_m": float(self.radius.to("meter").magnitude),
            "sphere_count": self.sphere_count,
            "max_placement_attempts": self.max_placement_attempts,
            "placement": "sequential_nonoverlapping_contained",
        }

    def sphere_centers(self, *, grid: Grid, seed: int = 0) -> Quantity:
        """Generate nonoverlapping sphere centres for one seed.

        Parameters
        ----------
        grid : Grid
            Finite voxel domain that must contain every sphere.
        seed : int, default=0
            Nonnegative 32-bit generation seed.

        Returns
        -------
        Quantity
            Sphere centres in the grid's length units, shape
            ``(sphere_count, 3)``.

        Raises
        ------
        ValueError
            If spheres cannot fit or placement attempts are exhausted.
        """

        grid = Grid._resolve(grid=grid)

        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed must be an integer between 0 and 4294967295.")

        seed = int(seed)

        available_half_width = np.asarray(grid.shape) * grid.spacing / 2 - self.radius

        if np.any(available_half_width < 0):
            raise ValueError("The sphere diameter must fit inside every grid dimension.")

        sphere_volume = self.sphere_count * (4 * np.pi / 3) * self.radius**3

        if sphere_volume > grid.volume:
            raise ValueError("Nonoverlapping spheres cannot fit: their total volume exceeds the grid volume.")

        generator = np.random.default_rng(seed)

        accepted_centers = np.zeros((self.sphere_count, 3)) * grid.spacing

        accepted_count = 0

        for _ in range(self.max_placement_attempts):
            proposed_center = generator.uniform(-1, 1, size=3) * available_half_width

            squared_center_distances = np.sum((accepted_centers[:accepted_count] - proposed_center) ** 2, axis=1)

            if np.any(squared_center_distances < (2 * self.radius) ** 2):
                continue

            accepted_centers[accepted_count] = proposed_center

            accepted_count += 1

            if accepted_count == self.sphere_count:
                return accepted_centers

        raise ValueError(
            f"Could only place {accepted_count} of {self.sphere_count} nonoverlapping spheres "
            f"after {self.max_placement_attempts} proposals; reduce sphere_count or radius, "
            "or increase max_placement_attempts."
        )

    def to_volume(self, *, grid: Grid, seed: int = 0) -> "Volume":
        """Sample the sphere material at voxel centres on an explicit grid.

        Parameters
        ----------
        grid : Grid
            Explicit voxel grid.
        seed : int, default=0
            Seed determining the sphere centres.

        Returns
        -------
        Volume
            Sampled refractive-index contrast with placement provenance.
        """

        from ...volume import Volume

        sphere_centers = self.sphere_centers(
            grid=grid,
            seed=seed,
        )

        positions = grid.positions

        delta_refractive_index = np.zeros(grid.shape)

        region_labels = np.zeros(grid.shape, dtype=np.int32)

        for number, sphere_center in enumerate(sphere_centers, start=1):
            sphere_mask = np.sum((positions - sphere_center) ** 2, axis=-1) <= self.radius**2

            region_labels[sphere_mask] = number
            delta_refractive_index[sphere_mask] = self.sphere_refractive_index - self.background_refractive_index

        return Volume(
            delta_refractive_index=delta_refractive_index,
            _region_labels=region_labels,
            background_refractive_index=self.background_refractive_index,
            grid=grid,
            medium=self,
            seed=seed,
        )
