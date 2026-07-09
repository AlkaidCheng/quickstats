# quickstats CI/software image: a conda-forge environment (ROOT + the full
# quickstats dependency stack, defined in environment.yml), built once and
# cached in the project container registry. Everything, including ROOT, comes
# from conda-forge, so the image does not depend on a prebuilt ROOT image.
#
# Local build:  docker build -t quickstats-ci .
#
# CI jobs install the freshly-checked-out quickstats into this environment
# (pip install . --no-deps); the package is not baked in here.

# conda-forge base (mamba + conda-forge preconfigured). :latest tracks a current
# toolchain; the image is cached and only rebuilt when environment.yml changes.
# Fully qualified (docker.io/...) so Buildah, which enforces short-name resolution
# and cannot prompt in CI, resolves the base without a registry prompt; Docker
# treats this identically.
FROM docker.io/condaforge/miniforge3:latest

# Create the environment from environment.yml (the single source of truth for the
# image's software stack), then drop caches to keep the image lean.
COPY environment.yml /tmp/environment.yml
RUN conda env create -f /tmp/environment.yml \
    && conda clean -afy

# Bake the environment onto PATH plus ROOT's key activation variables so ROOT,
# the compiler and the python stack resolve even when the entrypoint is bypassed
# (as GitLab CI does). CI jobs additionally source the conda profile and
# `conda activate quickstats` to pick up the full compiler activation that ROOT's
# ACLiC needs to compile the C++ macros.
ENV CONDA_DEFAULT_ENV=quickstats \
    PATH=/opt/conda/envs/quickstats/bin:${PATH} \
    ROOTSYS=/opt/conda/envs/quickstats \
    LD_LIBRARY_PATH=/opt/conda/envs/quickstats/lib

# Sanity check: ROOT/PyROOT, the XRootD bindings and the numeric stack import.
RUN python -c "import ROOT, XRootD, numpy, scipy; print('image OK: ROOT', ROOT.gROOT.GetVersion(), '| numpy', numpy.__version__)"
