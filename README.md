# Stellar spectrum fitting with ZPEKTR and ADVI

## OCEANS — Overcoming challenges in the evolution and nature of massive stars

[OCEANS](https://cordis.europa.eu/project/id/101183150) investigates how stellar companions affect the properties and evolution of massive stars. The project uses public astronomical archives and machine learning to identify and classify massive stars in binary and multiple systems.

Developed as part of OCEANS, this Python tool estimates stellar parameters by fitting observed spectra to a grid of synthetic ZPEKTR spectra. An optional Bayesian analysis uses a local polynomial Ridge model and automatic differentiation variational inference (ADVI). The included 27-model grid and simulated observation let users test whether the fit recovers the known input parameters.

**Funding.** The European Union funds OCEANS through the Horizon Europe Marie Skłodowska-Curie Actions (MSCA), grant agreement No. 101183150. The project runs from 1 January 2025 to 31 December 2028. [Project DOI](https://doi.org/10.3030/101183150).

## Citing ZPEKTR

The bundled grid contains synthetic spectra generated with ZPEKTR. If you use ZPEKTR spectra in your research, please cite the paper describing the code.

Levenhagen, R. S., Curé, M., Arcos, C., Diaz, M. P., Araya, I., Amôres, E. B., Turis-Gallo, D., & Concha, D. (2024). [ZPEKTR: A code for spectral synthesis of fast-rotating stars](https://scixplorer.org/abs/2024A%26A...685A..57L/abstract). *Astronomy & Astrophysics*, **685**, A57. [DOI 10.1051/0004-6361/202348570](https://doi.org/10.1051/0004-6361/202348570).

## Fitting method

The program compares normalized spectra over 4462–4488 Å. For each synthetic spectrum, it tests wavelength shifts from −2 to +2 Å in 0.2 Å steps and fits a continuum offset and slope. The optional Bayesian step uses full-rank ADVI in Stan.

## Quick start on Linux

Run these commands from the project root using Python 3.11.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
python advi3_zpektr.py --input demo/observations --grid demo/grid \
  --list demo/models.txt --output results/demo --skip-advi
```

Open `results/demo/Jdemo/fit.png`. The expected fit has a temperature of 16,500 K and zero wavelength shift. Only temperature varies in this artificial grid. The generator creates `demo/` once and stops if the directory already exists.

Run `python -m unittest` to test both examples in temporary output directories. GitHub Actions runs these tests on each push and pull request.

## Bundled ZPEKTR grid

Once you have installed the basic dependencies, you can run this example without running the generator.

```bash
python advi3_zpektr.py --input examples/zpektr/observations \
  --grid examples/zpektr/grid --list examples/zpektr/models.txt \
  --output results/zpektr --skip-advi
```

The [example directory](examples/zpektr) contains 27 synthetic spectra from the 227,500-model ZPEKTR grid. They come from a single-precision cache interpolated onto a wavelength grid from 4455 to 4496 Å in 0.1 Å steps.

| Parameter | Values |
| --- | --- |
| Effective temperature | 17,000, 18,000 and 19,000 K |
| log g | 3.9, 4.0 and 4.1 |
| Inclination | 30°, 50° and 70° |
| Rotation fraction | 0.5 |
| Microturbulence | 2 km/s |
| Helium number abundance | 0.1 |

The simulated observation `Jdemo` uses the central model with Gaussian noise added to the normalized flux (standard deviation 0.002, NumPy `default_rng(42)`). Check `results/zpektr/Jdemo/result.json` for **18,000 K, log g 4.0, inclination 50° and a shift of 0 Å**. The expected root mean square error (RMSE) is approximately 0.00195.

To try ADVI, follow the installation instructions below, remove `--skip-advi` and use a fresh output directory such as `results/zpektr-advi`. In a local test, both runs converged, but the emulator's test RMSE (0.00060) exceeded the threshold of 25% of the reference RMSE (0.00049). The program therefore reported `unreliable_local_approximation`. Recovering a model already in the grid tests the software but cannot establish accuracy on real stars.

## Using your own data

Provide space- or tab-separated text files with at least 20 finite data points. The first two columns must contain strictly increasing wavelengths in Å and normalized flux, respectively. Start comment lines with `#`.

```text
data/
  observations/
    J001/
      J001.dat
  grid/
    zpk-t16500g4.0m4.0r3.31i45o0.5v2a0.1.dat
  models.txt
```

- `--input` points to the directory containing the `J*` subdirectories. If `J001.dat` is missing, the program tries `J001_observed_rebinned.dat`. Each observation must cover at least 20 points on the 0.1 Å grid within the fitting window.
- `--grid` contains synthetic spectra covering 4455–4496 Å. The filename fields encode temperature in K (`t`), log g (`g`), mass and radius in solar units (`m`, `r`), inclination in degrees (`i`), rotation fraction (`o`), microturbulence in km/s (`v`) and helium number abundance (`a`).
- `--list` specifies a file with one synthetic spectrum filename per line. Omit headers and duplicate entries.
- `--output` sets the output directory (default `results/`). Use a fresh directory when changing data or settings. The cache checks the model list and grid path but cannot detect changes to the contents of a spectrum under the same filename.

## Running ADVI

Install Make and a C++ compiler compatible with CmdStan. If the MESA SDK causes a compiler conflict, open a shell without the SDK enabled. Activate your Python environment and install the dependencies and CmdStan as needed.

```bash
python -m pip install -r requirements-advi.txt
python -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.39.0')"
python advi3_zpektr.py --input data/observations --grid data/grid \
  --list data/models.txt --output results/advi
```

If you already have CmdStan, skip the second command and add `--cmdstan /path/to/cmdstan-2.39.0` to the fitting command if needed. Initial compilation may take several minutes.

ADVI requires at least six models to form training, selection and test sets, with at least two temperatures and exactly one mass per temperature. This minimum does not guarantee accuracy. Use a dense grid spanning all six free parameters. The program interpolates mass as a function of temperature and derives radius from mass and surface gravity.

## Interpreting results

Start with `consolidated_parameters.csv` and `input_problems.json`. Each fitted star has a `result.json`, a `fit_spectrum.csv`, a `fit.png` and a ranked list of up to 100 models. If the program cannot read a synthetic spectrum, it stops and records the issue in `cache/grid_errors.json`.

Check `advi_status` and `advi_diagnostics.json` before using the quantiles in `advi_parameters.csv`. The program can finish even when inference fails. The status `provisional_local` means the fit passed the local error checks and the two random seeds produced consistent estimates. Treat `unreliable_local_approximation` as a warning that the estimates are unreliable.

The range of near-optimal models measures sensitivity. RMSE is descriptive. The fit does not use observed flux uncertainties, and the quantiles depend on the emulator, the fixed wavelength shift and the estimated residual correlation. A single spectral window may admit multiple solutions.
