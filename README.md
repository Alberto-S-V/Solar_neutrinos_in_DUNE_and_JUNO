## Solar neutrinos in DUNE and JUNO

This code simulates the expected number of solar neutrino events and the $\chi^2$ for both DUNE and JUNO
when non-standard neutrino interactions (NSI) are present.

If you use this code for a scientific publication or talk, please cite: 

P. Coloma and A. Sánchez-Vargas, "A Solar Boost to New Physics searches at Future Neutrino Oscillation Experiments" (arXiv:2612.27549 [hep-ph])

The code calculates:
- Matter-enhanced oscillation probabilities in the Sun and Earth, including NSI effects.
- DUNE elastic scattering (ES) and charged current (CC) event rates.
- JUNO elastic scattering event rates.
- Detector resolution, efficiencies, exposure, fiducial-volume effects, and backgrounds.
- $\chi^2$ grids with nuisance parameters for solar neutrino flux normalization, backgrounds and
  DUNE charged current events normalization.

## Repository layout
| Path | Purpose |
| --- | --- |
| `parameters.py` | Physical constants, oscillation parameters, detector parameters, default binning over energy and zenith angles, and $\chi^2$ settings. |
| `solar_fluxes.py` | Solar neutrino fluxes from the BS05(OP) model. |
| `earth_layers.py` | PREM Earth-density profiles and detector exposure weights. |
| `density_matrix.py` | Three-flavor density matrix evolution, NSI mapping from a two-family description, and Earth-averaged probabilities. |
| `xsec.py` | Elastic scattering cross section and DUNE argon CC cross section. |
| `events.py` | Detector exposures, resolutions, efficiencies and smearing. Signal events and backgrounds. |
| `chi2_functions.py` | Nuisance-parameter minimization and DUNE/JUNO $\chi^2$. |
| `usage_example.ipynb` | Worked examples for event calculations and $\chi^2$ grids. |
| `Files/` | Solar fluxes, detector backgrounds, PREM model and CC cross section inputs. |
## Requirements
The package is tested with Python and the following packages are required:
- `numpy`
- `pandas`
- `scipy`
- `tqdm`

For the example notebook, also install:
- `matplotlib`
- `jupyter` or `jupyterlab`
## Installation
Clone the repository and install the Python dependencies:
```bash
git clone https://github.com/Alberto-S-V/Solar_neutrinos_in_DUNE_and_JUNO.git
cd Solar_neutrinos_in_DUNE_and_JUNO
python -m pip install numpy pandas scipy tqdm matplotlib jupyter
```
Run it from the repository root so that the relative paths under `Files/` can be resolved.

## License

This project is licensed under the GNU General Public License
version 3 or, at your option, any later version (GPL-3.0-or-later).

You are free to use, study, modify, and redistribute this software
under the terms of the license.

See the [LICENSE](LICENSE) file for the complete license text.
