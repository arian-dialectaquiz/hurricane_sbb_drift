# hurricane_sbb_drift

Analysis and figure codes for a study of how Hurricane Catarina (March 2004) changed the dispersion of the water over the South Brazil Bight. The study compares ROMS simulations with and without the wind stress and the tide, sampled with OpenDrift Lagrangian particles, and quantifies how much of the kinetic energy that each forcing adds becomes eddy diffusivity.

Authors of the study are Arian Dialectaquiz and Marcelo Dottori (Instituto Oceanográfico, Universidade de São Paulo).

## What is here

| Files | Role |
|---|---|
| `fig_NN_compute.py` | Computes the statistics of one figure of the main text and saves them |
| `fig_NN_plot.py` | Draws that figure from the saved statistics |
| `sup_NN_compute.py`, `sup_NN_plot.py` | The same for the figures of the Supplementary Material |
| `paper.py` | Settings shared by every script (experiment design, frequency bands, figure style) |
| `eulerian.py` | Reading of the ROMS fields |
| `lagrangian.py` | Lagrangian statistics (residual velocity, autocovariance, eddy diffusivity, bootstrap intervals) |
| `vorticity.py` | Relative vorticity and near-inertial phase along the trajectories |

The number in a file name is the order in which the codes were written, which is not always the number of the printed figure.

## Requirements

Python 3 with numpy, scipy, xarray, netCDF4, pandas, matplotlib, cartopy and cmocean.

The scripts also import four modules of the OpenDrift run package of the experiments (`config`, `traj_io`, `roms_archive` and `make_seeds`), which hold the location of the model output and the design of the Lagrangian experiments. These modules are not part of this repository and are available on request. `paper.py` looks for them in a folder named `hurricane_diff` beside the scripts, or in the folder given by the environment variable `HURRICANE_DIFF`.

## How to run

Set the environment variable, then run a compute script followed by its plot script.

```
export HURRICANE_DIFF=/path/to/hurricane_diff
python fig_01_compute.py
python fig_01_plot.py
```

Each compute script writes its results to its own output folder, which the plot script reads. A few scripts also read files written by another compute script. When such a file is missing, the error names it, and its folder tells which compute script to run first.

## Data

The ROMS output and the OpenDrift trajectories are not part of this repository. The forcing and validation products used in the study are public and are cited in the manuscript.

## Models

The source code of ROMS is distributed at https://github.com/myroms/roms and that of OpenDrift at https://github.com/OpenDrift/opendrift.

## Contact

Arian Dialectaquiz, arian.santos@usp.br
