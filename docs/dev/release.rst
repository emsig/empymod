Making a release
================

Creating a «New Release» on GitHub triggers the deployment. A few things have
to be done beforehand and checked afterwards.

1. Update ``CHANGELOG.rst``: rename the section ``*latest*`` to the new
   version, ``vX.Y.Z: Short title``, with the date, within its series
   (``vX.Y.x``). Merge it into ``main``.

2. Create a «New Release» on GitHub with the tag ``vX.Y.Z``. The version
   number of the package comes from this tag (``setuptools-scm``).

3. The release triggers the ``deploy`` job of the workflow ``linux.yml``, which
   uploads to `PyPI <https://pypi.org/project/empymod>`_ with trusted
   publishing (no tokens): PyPI and Test PyPI accept uploads from the workflow
   ``linux.yml`` in the GitHub environment ``pypi``. Renaming the workflow file
   requires updating the publisher on both sites.

4. The new version on PyPI makes the conda-forge bot open a PR in the
   `feedstock <https://github.com/conda-forge/empymod-feedstock>`_. It is not
   merged automatically: a maintainer has to check and merge it. If the
   dependencies, the minimum Python version (``python_min``), or the build
   requirements changed, the recipe has to be updated in that PR.

5. After the release, check that:

   - `PyPI <https://pypi.org/project/empymod>`_ deployed;
   - `conda-forge <https://anaconda.org/conda-forge/empymod>`_ deployed;
   - `Zenodo <https://doi.org/10.5281/zenodo.593094>`_ minted a DOI;
   - `empymod.emsig.xyz <https://empymod.emsig.xyz>`_ created a tagged version.


CI automatic and manual bits
----------------------------

Automatic
`````````

- Testing on `GitHub Actions <https://github.com/emsig/empymod/actions>`_
  includes:

  - Tests using ``pytest`` (Linux, macOS, Windows)
  - Linting / code style with ``flake8``
  - Ensure all http(s)-links work (``sphinx -b linkcheck``)
  - Every push to ``main`` is uploaded to `Test PyPI
    <https://test.pypi.org/project/empymod>`_; releases to PyPI.

- Line-coverage with ``pytest-cov`` on `Coveralls
  <https://coveralls.io/github/emsig/empymod>`_
- Code-quality on `Codacy
  <https://app.codacy.com/gh/emsig/empymod/dashboard>`_
- Manual on `ReadTheDocs <https://empymod.emsig.xyz/en/latest>`_
- DOI minting on `Zenodo <https://doi.org/10.5281/zenodo.593094>`_
- Updates of the GitHub Actions with Dependabot (one PR per month)

Manual
``````

- Benchmarks with `Airspeed Velocity <https://emsig.xyz/empymod-asv>`_
  (``asv``)


Useful things
-------------

- To check the package locally before a release (e.g., if the README
  changed), build it and check it with ``twine``::

       python -m build
       twine check dist/*

- Every push to ``main`` is on Test PyPI, so a version can be installed from
  there before the release::

       pip install -i https://test.pypi.org/simple/ \
           --extra-index-url https://pypi.org/simple/ empymod
