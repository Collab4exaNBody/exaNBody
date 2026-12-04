[![CPU GCC](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/cmake_gcc.yml/badge.svg?branch=main)](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/cmake_gcc.yml)
[![CPU Clang](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/cmake_clang.yml/badge.svg?branch=main)](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/cmake_clang.yml)
[![GPU CUDA](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/cuda.yml/badge.svg?branch=main)](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/cuda.yml)
[![GPU HIP](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/hip.yml/badge.svg?branch=main)](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/hip.yml)
[![ExaDEM](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/ExaDEM.yml/badge.svg?branch=main)](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/ExaDEM.yml)
[![CPU macOS](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/cmake_macos.yml/badge.svg)](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/cmake_macos.yml)
[![Python API](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/python.yml/badge.svg)](https://github.com/Collab4exaNBody/exaNBody/actions/workflows/python.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

# exaNBody

![](doc/exaNBody-logo.png)

exaNBody is a software platform to build-up numerical simulations solving N-Body like problems.
Typical applications include Molecular Dynamics, particle based fluid simulations using methods such as Smooth Particle Hydrodynamics (SPH) or rigid body simulations using methods such as Discrete Element Method (DEM).
It uses standard and widely adopted technologies such as C++17, YAML, OpenMP , Cuda or HIP.

## Documentation

The Documentation is available at:

- [Github](https://github.com/Collab4exaNBody/doc_exaNBody.git)
- [Website](https://collab4exanbody.github.io/exaDEM/)

## Quick start

exaNBody is built on top of an installed [onika](https://github.com/Collab4exaNBody/onika), with the same compilers:

```bash
source install-onika/bin/setup-env.sh
cmake -S exaNBody -B build-exanbody -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=$PWD/install-exanbody -Donika_DIR=$PWD/install-onika
cmake --build build-exanbody -j 8 --target install
```

Build recipes for specific machines (clusters, CUDA, macOS) are in `doc/build-examples.txt`.

## Citing exaNBody in your papers 

```
Thierry Carrard, Raphaël Prat, Guillaume Latu, Killian Babilotte, Paul Lafourcade, Lhassan Amarsid, and Laurent Soulard. 2024. ExaNBody: A HPC Framework for N-Body Applications. In Euro-Par 2023: Parallel Processing Workshops: Euro-Par 2023 International Workshops, Limassol, Cyprus, August 28 – September 1, 2023, Revised Selected Papers, Part I. Springer-Verlag, Berlin, Heidelberg, 342–354. https://doi.org/10.1007/978-3-031-50684-0_27
```

Bibtex:

```
@inproceedings{carrard2023exanbody,
  title={ExaNBody: a HPC framework for N-Body applications},
  author={Carrard, Thierry and Prat, Rapha{\"e}l and Latu, Guillaume and Babilotte, Killian and Lafourcade, Paul and Amarsid, Lhassan and Soulard, Laurent},
  booktitle={European Conference on Parallel Processing},
  pages={342-354},
  year = {2024},
  isbn = {978-3-031-50683-3},
  publisher = {Springer-Verlag},
  address = {Berlin, Heidelberg},
  url = {https://doi.org/10.1007/978-3-031-50684-0_27},
  doi = {10.1007/978-3-031-50684-0_27}
}
```
