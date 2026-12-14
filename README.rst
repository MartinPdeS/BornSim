BornSim
========

.. image:: https://raw.githubusercontent.com/MartinPdeS/BornSim/HEAD/docs/images/logo-light.svg#gh-light-mode-only
   :alt: BornSim logo
   :width: 100%

.. image:: https://raw.githubusercontent.com/MartinPdeS/BornSim/HEAD/docs/images/logo-dark.svg#gh-dark-mode-only
   :alt: BornSim logo
   :width: 100%

Vector Born-series scattering from continuous random dielectric media

|mps-pypi| |mps-downloads| |mps-pypi-release|

|mps-conda| |mps-conda-downloads| |mps-conda-release|

Construct a refractive-index volume and calculate its vector scattering field order
by order. Compare successive Born terms and check the integral-equation residual
before interpreting the angular distribution.

See the `usage guide <https://github.com/MartinPdeS/BornSim/blob/HEAD/USAGE.rst>`__ for further examples and implementation details.

|mps-docs| |mps-python|

.. figure:: https://raw.githubusercontent.com/MartinPdeS/BornSim/HEAD/docs/images/bornsim_phase_function_3d.png

   Directional scattering phase density from a seeded refractive-index volume.

Installation
------------

Requires Python ``>=3.11``.

**PyPI**

.. code-block:: bash

   python -m pip install BornSim

**Conda · martinpdes channel**

.. code-block:: bash

   conda install -c martinpdes bornsim

Normalize a phase function
--------------------------

A phase function is a density per steradian. After explicit azimuth averaging,
2*pi*p(theta)*sin(theta) is the polar-angle probability density per radian.
Full solid-angle sampling supplies normalization separately at each Born order.
An angular cut alone cannot provide this normalization.

.. code-block:: python

   # sphinx_gallery_thumbnail_path = "_static/gallery_thumbnails/phase_normalization.png"

   import matplotlib.pyplot as plt
   import numpy as np

   from bornsim import Grid, Solver, Source, Sphere, StructuredMedium
   from bornsim.units import ureg

   grid = Grid(
       shape=(12, 12, 12),
       spacing=20 * ureg.nanometer,
   )

   sphere = Sphere(
       radius=70 * ureg.nanometer,
       refractive_index=1.35,
   )

   medium = StructuredMedium()

   medium.add_background(refractive_index=1.33)

   medium.add_structures(sphere)

   volume = medium.to_volume(grid=grid)

   # %%
   volume_figure = volume.plot_3d(
       field="refractive_index",
   )

   # %%
   source = Source(wavelength=633 * ureg.nanometer)

   solver = Solver(
       source=source,
       order=3,
   )

   result = solver.solve(target=volume)

   averaged = result.azimuth_average()

   theta = averaged.angles.to("radian").magnitude

   phase_density = averaged.phase_function.to("1 / steradian").magnitude

   # %%
   figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

   for order in (1, 2, 3):
       polar_density = 2 * np.pi * phase_density[order - 1] * np.sin(theta)

       axes[0].plot(theta, phase_density[order - 1], label=f"Order {order}")

       axes[1].plot(theta, polar_density, label=f"Order {order}")

   axes[0].set(ylabel="Phase density (sr⁻¹)")

   axes[1].set(ylabel="Polar-angle density (rad⁻¹)")

   for axis in axes:
       axis.set(xlabel="Polar angle (radians)")

       axis.legend()

   plt.show()

`View the example source <https://github.com/MartinPdeS/BornSim/blob/HEAD/docs/examples/results/phase_normalization.py>`__.

Documentation
-------------

Use the `BornSim documentation <https://martinpdes.github.io/BornSim/docs/latest/>`__ to work through
examples and look up the inputs and return values of individual functions.

Contributing
------------

|mps-ci| |mps-coverage|

For an editable source installation:

.. code-block:: bash

   git clone https://github.com/MartinPdeS/BornSim.git
   cd BornSim
   python -m pip install -e .

For development setup, tests, and pull requests, see the `contributing guide <https://github.com/MartinPdeS/BornSim/blob/HEAD/CONTRIBUTING.md>`__.

Contact
-------

For questions, contact `Martin Poinsinet de Sivry-Houle <mailto:martin.poinsinet.de.sivry@gmail.com?subject=BornSim>`__.

License
-------

BornSim is licensed under `MIT <https://github.com/MartinPdeS/BornSim/blob/HEAD/LICENSE>`__.

.. |mps-python| image:: https://img.shields.io/pypi/pyversions/bornsim.svg?style=flat&labelColor=282D35&logoColor=white&label=Python&logo=python&color=505E70
   :height: 22px
   :alt: Supported Python versions
   :target: https://pypi.org/project/bornsim/

.. |mps-pypi| image:: https://img.shields.io/pypi/v/bornsim.svg?style=flat&labelColor=282D35&logoColor=white&label=PyPI&logo=pypi&color=23679C
   :width: 110px
   :height: 22px
   :alt: PyPI version
   :target: https://pypi.org/project/bornsim/

.. |mps-downloads| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fpepy.tech%2Fbadge%2Fbornsim&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Total+downloads&logo=simpleanalytics&color=23679C
   :width: 165px
   :height: 22px
   :alt: Total PyPI downloads
   :target: https://pepy.tech/projects/bornsim

.. |mps-pypi-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fpypi.org%2Frss%2Fproject%2Fbornsim%2Freleases.xml&query=substring%28%2Frss%2Fchannel%2Fitem%5B1%5D%2FpubDate%2C+6%2C+11%29&style=flat&labelColor=282D35&logoColor=white&label=Released&logo=pypi&color=23679C
   :width: 167px
   :height: 22px
   :alt: Latest PyPI release date
   :target: https://pypi.org/project/bornsim/#history

.. |mps-docs| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/BornSim/deploy_documentation.yml?style=flat&labelColor=282D35&logoColor=white&label=Docs&logo=readthedocs
   :height: 22px
   :alt: Documentation
   :target: https://martinpdes.github.io/BornSim/docs/latest/

.. |mps-ci| image:: https://img.shields.io/github/actions/workflow/status/MartinPdeS/BornSim/tests.yml?style=flat&labelColor=282D35&logoColor=white&label=Tests&logo=githubactions
   :height: 22px
   :alt: Tests
   :target: https://github.com/MartinPdeS/BornSim/actions/workflows/tests.yml

.. |mps-coverage| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fraw.githubusercontent.com%2FMartinPdeS%2FBornSim%2Fpython-coverage-comment-action-data%2Fbadge.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Coverage&logo=codecov&color=505E70
   :height: 22px
   :alt: Test coverage
   :target: https://htmlpreview.github.io/?https://github.com/MartinPdeS/BornSim/blob/python-coverage-comment-action-data/htmlcov/index.html

.. |mps-conda| image:: https://img.shields.io/conda/vn/martinpdes/bornsim?style=flat&labelColor=282D35&logoColor=white&label=Conda&logo=anaconda&color=286A50
   :width: 110px
   :height: 22px
   :alt: Conda version
   :target: https://anaconda.org/martinpdes/bornsim

.. |mps-conda-downloads| image:: https://img.shields.io/conda/dn/martinpdes/bornsim?style=flat&labelColor=282D35&logoColor=white&label=Total+downloads&logo=simpleanalytics&color=286A50
   :width: 165px
   :height: 22px
   :alt: Total Conda downloads
   :target: https://anaconda.org/martinpdes/bornsim

.. |mps-conda-release| image:: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fanaconda.org%2Fmartinpdes%2Fbornsim%2Fbadges%2Flatest_release_date.svg&query=%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2Ftext%28%29&style=flat&labelColor=282D35&logoColor=white&label=Released&logo=anaconda&color=286A50
   :width: 167px
   :height: 22px
   :alt: Latest Conda release date
   :target: https://anaconda.org/martinpdes/bornsim
