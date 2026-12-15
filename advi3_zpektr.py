#!/usr/bin/env python3
"""ZPEKTR: exhaustive discrete reference fit and validated local CmdStan ADVI."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
import hashlib
import json
import re
import time
import traceback
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = [
    "Teff_K",
    "logg",
    "mass_Msun",
    "radius_Rsun",
    "inclination_deg",
    "omega_fraction",
    "microturbulence_kms",
    "helium_number_abundance",
]
FREE_COLUMNS = [0, 1, 4, 5, 6, 7]
PATTERN = re.compile(
    r"^zpk-t(\d+)g([\d.]+)m([\d.]+)r([\d.]+)i([\d.]+)o([\d.]+)v([\d.]+)a([\d.]+)\.dat$"
)


def parse_filename(filename):
    match = PATTERN.fullmatch(Path(filename).name)
    if not match:
        raise ValueError("Invalid eight-parameter ZPEKTR name: " + filename)
    return np.array([float(x) for x in match.groups()])


def read_spectrum(path):
    a = np.loadtxt(path, usecols=(0, 1), ndmin=2)
    if len(a) < 20 or not np.isfinite(a).all():
        raise ValueError("Insufficient points or nonfinite wavelength/flux")
    if np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError("Wavelengths must be strictly increasing; input preserved")
    return a


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


STAN = """
functions {
 real mass_at_temperature(real temp, array[] real temperatures, array[] real masses) {
   int K=size(temperatures);
   if (temp<=temperatures[1]) return masses[1];
   for (k in 1:(K-1)) {
     if (temp<=temperatures[k+1])
       return masses[k]+(masses[k+1]-masses[k])*(temp-temperatures[k])/(temperatures[k+1]-temperatures[k]);
   }
   return masses[K];
 }
}
data {
 int<lower=1> N; int<lower=1> F;
 vector[N] y; vector[N] x; vector[N] constant; matrix[F,N] beta;
 int<lower=0> extra_N; real<lower=0> extra_ss;
 array[F,8] int<lower=0> powers;
 vector[8] prior_mean; cov_matrix[8] prior_cov;
 vector[8] physical_low; vector[8] physical_span;
 int<lower=2> T; array[T] real temperatures; array[T] real masses;
 real<lower=0> sigma_ref;
}
transformed data {
 array[6] int indices = {1,2,5,6,7,8};
}
parameters {
 vector<lower=-1,upper=1>[6] free_par;
 real<lower=-0.03,upper=0.03> continuum;
 real<lower=-0.03,upper=0.03> slope;
 real<lower=0> sigma;
}
transformed parameters {
 vector[8] p;
 vector[8] physical;
 vector[F] features;
 vector[N] model_flux;
 physical=physical_low;
 for (j in 1:6) physical[indices[j]] += 0.5*physical_span[indices[j]]*(free_par[j]+1);
 physical[3] = mass_at_temperature(physical[1],temperatures,masses);
 physical[4] = sqrt(physical[3]*pow(10,4.43775-physical[2]));
 for (j in 1:8) {
   if (physical_span[j]>0) p[j] = 2*(physical[j]-physical_low[j])/physical_span[j]-1;
   else p[j]=0;
 }
 for (f in 1:F) {
   features[f] = 1;
   for (j in 1:8) if (powers[f,j]>0) features[f] *= pow(p[j],powers[f,j]);
 }
 model_flux = beta' * features + continuum*constant + slope*x;
}
model {
 p ~ multi_normal(prior_mean, prior_cov);
 continuum ~ normal(0,0.01); slope ~ normal(0,0.01);
 sigma ~ lognormal(log(sigma_ref),0.5);
 y ~ normal(model_flux,sigma);
 target += -extra_N*log(sigma)-0.5*extra_ss/square(sigma);
}
"""


def build_cache(out, model_list, folder):
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    names = [Path(s.strip()).name for s in model_list.read_text().splitlines() if s.strip()]
    if not names:
        raise ValueError("Empty grid list")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate entries in synthetic list")
    pars = np.array([parse_filename(n) for n in names])
    signature = hashlib.sha256(model_list.read_bytes()).hexdigest()
    wave = np.round(np.arange(4455, 4496.0001, 0.1), 5)
    manifest = cache / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["list_sha256"] != signature or old["folder"] != str(folder):
            raise ValueError("Cache mismatch: use a new output directory")
        if old["errors"]:
            raise ValueError(
                "Invalid grid. Check grid_errors.json and use a new output directory"
            )
        return names, pars, wave, np.load(cache / "flux.npy", mmap_mode="r")
    matrix = np.lib.format.open_memmap(
        cache / "flux.npy", mode="w+", dtype="float32", shape=(len(names), len(wave))
    )
    errors = []
    start = time.monotonic()
    for k, name in enumerate(names):
        try:
            a = read_spectrum(folder / name)
            if a[0, 0] > wave[0] or a[-1, 0] < wave[-1]:
                raise ValueError("Does not cover fitting region with shift margin")
            matrix[k] = np.interp(wave, a[:, 0], a[:, 1])
        except Exception as e:
            matrix[k] = np.nan
            errors.append({"file": name, "error": str(e)})
        if (k + 1) % 10000 == 0:
            matrix.flush()
            print(
                f"Grid {k + 1}/{len(names)} ({time.monotonic() - start:.0f}s)",
                flush=True,
            )
    matrix.flush()
    dump(cache / "grid_errors.json", errors)
    if errors:
        raise ValueError("Invalid grid. Check grid_errors.json")
    dump(
        manifest,
        {
            "list_sha256": signature,
            "folder": str(folder),
            "count": len(names),
            "errors": len(errors),
            "wave_start": float(wave[0]),
            "wave_end": float(wave[-1]),
            "step": 0.1,
        },
    )
    np.save(cache / "parameters.npy", pars)
    return names, pars, wave, matrix


def scan_grid(out, matrix, wave, obs, shifts, fitwave):
    # y = shifted synthetic flux + small continuum offset + linear tilt.
    # All stars retain separate likelihoods. Shared matrix operations only save IO.
    y = np.column_stack(obs)
    n, s = y.shape
    x = np.linspace(-1, 1, n)
    xx = x @ x
    signature = hashlib.sha256(
        y.tobytes() + shifts.tobytes() + wave.tobytes() + fitwave.tobytes()
    ).hexdigest()
    score_path = out / "cache" / f"scores-{signature[:12]}.npy"
    shift_path = out / "cache" / f"shifts-{signature[:12]}.npy"
    scanmanifest = out / "cache" / f"scan_manifest-{signature[:12]}.json"
    if (
        score_path.exists()
        and shift_path.exists()
        and scanmanifest.exists()
        and json.loads(scanmanifest.read_text())["sha256"] == signature
    ):
        return np.load(score_path), np.load(shift_path)
    scores = np.full((len(matrix), s), np.inf, dtype=np.float64)
    bestshift = np.zeros((len(matrix), s), dtype=np.int16)
    yy = np.sum(y * y, axis=0)
    sy = y.sum(0)
    xy = x @ y
    for j, shift in enumerate(shifts):
        ix = np.rint((fitwave - shift - wave[0]) / 0.1).astype(int)
        for lo in range(0, len(matrix), 4096):
            hi = min(lo + 4096, len(matrix))
            m = np.asarray(matrix[lo:hi][:, ix], dtype=float)
            sm = m.sum(1)[:, None]
            xm = (m @ x)[:, None]
            c = np.clip((sy - sm) / n, -0.03, 0.03)
            b = np.clip((xy - xm) / xx, -0.03, 0.03)
            ss = yy + np.sum(m * m, axis=1)[:, None] - 2 * m @ y
            ss += n * c * c - 2 * c * (sy - sm) + xx * b * b - 2 * b * (xy - xm)
            ss = np.maximum(ss, 0)
            ss[~np.isfinite(ss)] = np.inf
            better = ss < scores[lo:hi]
            scores[lo:hi][better] = ss[better]
            bestshift[lo:hi][better] = j
        print(
            f"Grid comparison shift {shift:+.1f} A ({j + 1}/{len(shifts)})", flush=True
        )
    np.save(score_path, scores)
    np.save(shift_path, bestshift)
    dump(scanmanifest, {"sha256": signature, "n_stars": s, "n_pixels": n})
    return scores, bestshift


def fit_advi(model, starout, pars, matrix, wave, fitwave, y, best, shift, sigma, rho):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import PolynomialFeatures

    # Local physical emulator; no inverse regression. Separate held-out spectra
    # quantify error, and final medians are checked against actual grid spectra.
    scale = np.ptp(pars, axis=0)
    scale[scale == 0] = 1
    if any(
        len(np.unique(pars[pars[:, 0] == t, 2])) != 1 for t in np.unique(pars[:, 0])
    ):
        raise ValueError(
            "Grid mass is no longer a single-valued function of temperature"
        )
    dist = np.sum(((pars - pars[best]) / scale) ** 2, axis=1)
    ix = np.rint((fitwave - shift - wave[0]) / 0.1).astype(int)
    ordered = np.argsort(dist)
    candidates = []
    for count in [1536, 512, 256]:
        near = ordered[:count]
        local = pars[near]
        low = local.min(0)
        high = local.max(0)
        physical_span = high - low
        span = physical_span.copy()
        span[span == 0] = 1
        z = 2 * (local - low) / span - 1
        z[:, physical_span == 0] = 0
        flux = np.asarray(matrix[near][:, ix], dtype=float)
        held = np.arange(len(near)) % 5 == 0
        held[0] = False
        test = np.arange(len(near)) % 5 == 1
        for degree, alpha in [(2, 0.01), (3, 0.01), (3, 0.001)]:
            poly = PolynomialFeatures(degree)
            features = poly.fit_transform(z[:, FREE_COLUMNS])
            train = ~(held | test)
            reg = Ridge(alpha=alpha, fit_intercept=False).fit(
                features[train], flux[train]
            )
            selection_error = float(
                np.sqrt(np.mean((reg.predict(features[held]) - flux[held]) ** 2))
            )
            candidates.append(
                (
                    selection_error,
                    near,
                    local,
                    low,
                    physical_span,
                    span,
                    z,
                    flux,
                    poly,
                    features,
                    alpha,
                    test,
                )
            )
    (
        selection_error,
        near,
        local,
        low,
        physical_span,
        span,
        z,
        flux,
        poly,
        features,
        alpha,
        test,
    ) = min(candidates, key=lambda c: c[0])
    test_reg = Ridge(alpha=alpha, fit_intercept=False).fit(features[~test], flux[~test])
    validation = float(
        np.sqrt(np.mean((test_reg.predict(features[test]) - flux[test]) ** 2))
    )
    beta = Ridge(alpha=alpha, fit_intercept=False).fit(features, flux).coef_.T
    powers = np.zeros((len(beta), 8), dtype=int)
    powers[:, FREE_COLUMNS] = poly.powers_
    cov = np.cov(z.T) + np.eye(8) * 0.002
    prior_mean = 2 * (pars[best] - low) / span - 1
    prior_mean[physical_span == 0] = 0
    design = np.column_stack([beta.T, np.ones(len(y)), np.linspace(-1, 1, len(y))])
    # AR(1) whitening accounts approximately for correlation in rebinned pixels.
    # rho is estimated from the discrete-reference residuals and then fixed.
    whitened = design.copy()
    whitened[0] *= np.sqrt(1 - rho * rho)
    whitened[1:] = design[1:] - rho * design[:-1]
    yw = y.copy()
    yw[0] *= np.sqrt(1 - rho * rho)
    yw[1:] = y[1:] - rho * y[:-1]
    u, s, v = np.linalg.svd(whitened, full_matrices=False)
    rank = int(np.sum(s > s[0] * 1e-10))
    u = u[:, :rank]
    compressed = u.T @ whitened
    projected = u.T @ yw
    extra_ss = max(float(yw @ yw - projected @ projected), 0)
    innovation_sigma = max(sigma * np.sqrt(1 - rho * rho), 1e-5)
    data = {
        "N": rank,
        "F": len(beta),
        "y": projected.tolist(),
        "x": compressed[:, -1].tolist(),
        "constant": compressed[:, -2].tolist(),
        "extra_N": len(y) - rank,
        "extra_ss": extra_ss,
        "beta": compressed[:, :-2].T.tolist(),
        "powers": powers.tolist(),
        "prior_mean": prior_mean.tolist(),
        "prior_cov": cov.tolist(),
        "sigma_ref": innovation_sigma,
        "physical_low": low.tolist(),
        "physical_span": physical_span.tolist(),
        "T": len(np.unique(pars[:, 0])),
        "temperatures": np.unique(pars[:, 0]).tolist(),
        "masses": [
            float(np.unique(pars[pars[:, 0] == t, 2])[0]) for t in np.unique(pars[:, 0])
        ],
    }
    dump(starout / "advi_data.json", data)
    results = []
    prediction_draws = []
    diagnostics = []
    init = {
        "free_par": np.clip(prior_mean[[0, 1, 4, 5, 6, 7]], -0.95, 0.95).tolist(),
        "continuum": 0.0,
        "slope": 0.0,
        "sigma": innovation_sigma,
    }
    for seed in [1729, 2718]:
        runout = starout / f"advi_seed_{seed}"
        runout.mkdir(exist_ok=True)
        try:
            fit = model.variational(
                data=data,
                seed=seed,
                inits=init,
                sig_figs=10,
                algorithm="fullrank",
                iter=24000,
                grad_samples=10,
                elbo_samples=200,
                eval_elbo=100,
                tol_rel_obj=0.001,
                draws=2000,
                require_converged=True,
                output_dir=str(runout),
                timeout=120,
            )
            draws = fit.variational_sample
            cols = list(fit.column_names)
            pdraw = draws[:, [cols.index(f"p[{j}]") for j in range(1, 9)]]
            physical = draws[:, [cols.index(f"physical[{j}]") for j in range(1, 9)]]
            pd.DataFrame(physical, columns=LABELS).to_csv(
                runout / "physical_samples.csv", index=False
            )
            results.append(physical)
            subset = np.arange(0, len(draws), max(len(draws) // 300, 1))
            cdraw = draws[subset, cols.index("continuum")]
            bdraw = draws[subset, cols.index("slope")]
            predictions = (
                poly.transform(pdraw[subset][:, FREE_COLUMNS]) @ beta
                + cdraw[:, None]
                + bdraw[:, None] * np.linspace(-1, 1, len(y))
            )
            prediction_draws.append(predictions)
            diagnostics.append(
                {
                    "seed": seed,
                    "converged": True,
                    "csv_files": [Path(f).name for f in fit.runset.csv_files],
                }
            )
        except Exception as e:
            diagnostics.append({"seed": seed, "converged": False, "error": str(e)})
    detail = {
        "heldout_emulator_rmse": validation,
        "sigma_reference": sigma,
        "runs": diagnostics,
        "local_grid_models": len(near),
        "polynomial_degree": poly.degree,
        "ridge_alpha": alpha,
        "selection_holdout_rmse": selection_error,
        "emulator_candidates": [
            {
                "count": len(c[1]),
                "degree": c[8].degree,
                "alpha": c[10],
                "selection_rmse": c[0],
            }
            for c in candidates
        ],
        "fixed_local_parameters": [
            LABELS[j] for j in range(8) if physical_span[j] == 0
        ],
        "prior": "local correlated Gaussian regularization; six free parameters restricted to local grid box",
        "physical_constraints": "mass: piecewise linear interpolation of grid mass(Teff); radius: sqrt(mass*10^(4.43775-logg))",
        "uncertainties": "conditional on local emulator, grid constraints and fixed estimated AR1 residual correlation; observed errors unavailable",
        "residual_AR1_rho": rho,
        "innovation_sigma_reference": innovation_sigma,
        "wavelength_shift_fixed_A": float(shift),
    }
    if results:
        samples = np.concatenate(results)
        q = np.quantile(samples, [0.16, 0.5, 0.84], axis=0)
        pd.DataFrame(q.T, index=LABELS, columns=["q16", "median", "q84"]).to_csv(
            starout / "advi_parameters.csv"
        )
        med = q[1]
        nearest = int(np.argmin(np.sum(((pars - med) / scale) ** 2, axis=1)))
        pz = 2 * (med - low) / span - 1
        pz[physical_span == 0] = 0
        emu = poly.transform(pz[None][:, FREE_COLUMNS]) @ beta
        real = np.asarray(matrix[nearest, ix], dtype=float)
        difference = float(np.sqrt(np.mean((emu[0] - real) ** 2)))
        grid_z = 2 * (pars[nearest] - low) / span - 1
        grid_z[physical_span == 0] = 0
        grid_emu = poly.transform(grid_z[None][:, FREE_COLUMNS]) @ beta
        grid_emulator_error = float(np.sqrt(np.mean((grid_emu[0] - real) ** 2)))
        disagreement = float(
            np.max(
                np.abs(np.median(results[0], axis=0) - np.median(results[-1], axis=0))
                / span
            )
        )
        accepted = (
            len(results) == 2
            and validation < sigma * 0.25
            and grid_emulator_error < sigma * 0.5
            and disagreement < 0.1
        )
        predict = np.concatenate(prediction_draws)
        pq = np.quantile(predict, [0.16, 0.5, 0.84], axis=0)
        predict_rms = float(np.sqrt(np.mean((y - pq[1]) ** 2)))
        accepted = accepted and predict_rms <= sigma * 1.25
        detail.update(
            {
                "status": "provisional_local"
                if accepted
                else "unreliable_local_approximation",
                "nearest_grid_index": nearest,
                "median_to_grid_flux_rmse": difference,
                "nearest_grid_emulator_rmse": grid_emulator_error,
                "seed_disagreement_fraction_local_span": disagreement,
                "median": dict(zip(LABELS, med.tolist())),
                "q16": dict(zip(LABELS, q[0].tolist())),
                "q84": dict(zip(LABELS, q[2].tolist())),
                "advi_spectrum_rmse": predict_rms,
            }
        )
        pd.DataFrame(
            {
                "wavelength_A": fitwave,
                "observed": y,
                "advi_q16": pq[0],
                "advi_median": pq[1],
                "advi_q84": pq[2],
                "residual": y - pq[1],
            }
        ).to_csv(starout / "advi_fit_spectrum.csv", index=False)
        fig, axs = plt.subplots(
            2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )
        axs[0].plot(fitwave, y, label="Observed")
        axs[0].plot(fitwave, pq[1], label="ADVI median local spectrum")
        axs[0].fill_between(
            fitwave, pq[0], pq[2], alpha=0.25, label="16–84% mean spectrum"
        )
        axs[0].set_ylabel("Normalized flux")
        axs[0].legend()
        axs[0].set_title(
            f"{starout.name} | ADVI RMSE={predict_rms:.5f} | {detail['status']}"
        )
        axs[1].plot(fitwave, y - pq[1], color="black")
        axs[1].axhline(0, color="gray")
        axs[1].set_ylabel("Residual")
        axs[1].set_xlabel("Wavelength (A)")
        fig.tight_layout()
        fig.savefig(starout / "advi_fit.png", dpi=140)
        plt.close(fig)
        fig, axes = plt.subplots(2, 4, figsize=(14, 6))
        for j, ax in enumerate(axes.flat):
            ax.hist(samples[:, j], bins=30, color="steelblue")
            ax.axvline(pars[best, j], color="red")
            ax.set_title(LABELS[j])
        fig.suptitle(starout.name + " — Local ADVI (red: best discrete grid)")
        fig.tight_layout()
        fig.savefig(starout / "advi_marginals.png", dpi=130)
        plt.close(fig)
    else:
        detail["status"] = "failed_convergence"
    dump(starout / "advi_diagnostics.json", detail)
    return detail


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--grid", type=Path, required=True)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("results"))
    ap.add_argument(
        "--cmdstan", type=Path, help="CmdStan directory (default: CmdStanPy discovery)"
    )
    ap.add_argument("--skip-advi", action="store_true")
    args = ap.parse_args()
    args.grid = args.grid.resolve()
    if not args.grid.is_dir() or not args.input.is_dir() or not args.list.is_file():
        ap.error("Check --input and --grid directories and --list file")
    if not args.skip_advi:
        try:
            from cmdstanpy import CmdStanModel, set_cmdstan_path
        except ImportError:
            ap.error("Install requirements-advi.txt or use --skip-advi")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    w = np.round(np.arange(4462, 4488.0001, 0.1), 5)
    x = np.linspace(-1, 1, len(w))
    stars = []
    observed = []
    fitwaves = []
    originals = {}
    issues = []
    for directory in sorted(args.input.glob("J*")):
        if not directory.is_dir():
            continue
        path = directory / (directory.name + ".dat")
        sub = out / directory.name
        sub.mkdir(exist_ok=True)
        try:
            if not path.exists():
                fallback = directory / (directory.name + "_observed_rebinned.dat")
                if fallback.exists():
                    issues.append(
                        {
                            "star": directory.name,
                            "status": "rebinned_fallback_used",
                            "error": "Primary J*.dat missing; existing observed rebinned spectrum used",
                        }
                    )
                    path = fallback
            a = read_spectrum(path)
            ws = w[(w >= a[0, 0] - 1e-8) & (w <= a[-1, 0] + 1e-8)]
            if len(ws) < 20:
                raise ValueError("Insufficient overlap with fitting window")
            stars.append(directory.name)
            observed.append(np.interp(ws, a[:, 0], a[:, 1]))
            fitwaves.append(ws)
            originals[directory.name] = a
            if (sub / "problem.json").exists():
                (sub / "problem.json").unlink()
            dump(
                sub / "input_manifest.json",
                {
                    "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "native_points": len(a),
                    "native_bounds": a[[0, -1], 0].tolist(),
                },
            )
        except Exception as e:
            issue = {"star": directory.name, "status": "input_error", "error": str(e)}
            issues.append(issue)
            dump(sub / "problem.json", issue)
    if not stars:
        dump(out / "input_problems.json", issues)
        ap.error("No valid J* spectra. Check input_problems.json")
    names, pars, gw, matrix = build_cache(out, args.list, args.grid)
    if not args.skip_advi and (len(names) < 6 or len(np.unique(pars[:, 0])) < 2):
        ap.error("ADVI needs at least six models and two temperatures")
    shifts = np.round(np.arange(-2, 2.0001, 0.2), 3)
    scores = np.full((len(matrix), len(stars)), np.inf)
    shiftids = np.zeros_like(scores, dtype=np.int16)
    groups = {}
    for j, ws in enumerate(fitwaves):
        groups.setdefault((len(ws), ws[0], ws[-1]), []).append(j)
    for group in groups.values():
        sc, si = scan_grid(
            out, matrix, gw, [observed[j] for j in group], shifts, fitwaves[group[0]]
        )
        scores[:, group] = sc
        shiftids[:, group] = si
    model = None
    if not args.skip_advi:
        if args.cmdstan:
            set_cmdstan_path(str(args.cmdstan.resolve()))
        stan = out / "zpektr_local.stan"
        stan.write_text(STAN)
        model = CmdStanModel(stan_file=str(stan), cpp_options={"O": "1"})
    rows = []
    for j, star in enumerate(stars):
        sub = out / star
        y = observed[j]
        w = fitwaves[j]
        x = np.linspace(-1, 1, len(w))
        ss = scores[:, j]
        best = int(np.argmin(ss))
        shift = float(shifts[shiftids[best, j]])
        ix = np.rint((w - shift - gw[0]) / 0.1).astype(int)
        raw = np.asarray(matrix[best, ix], dtype=float)
        c = float(np.clip(np.mean(y - raw), -0.03, 0.03))
        b = float(np.clip(x @ (y - raw) / (x @ x), -0.03, 0.03))
        fitted = raw + c + b * x
        residual = y - fitted
        rms = float(np.sqrt(np.mean(residual**2)))
        # A descriptive residual scale, NOT a measured detector uncertainty.
        sigma = max(rms, 1e-5)
        noise = float(
            np.median(np.abs(np.diff(y, 2) - np.median(np.diff(y, 2))))
            / 0.67449
            / np.sqrt(6)
        )
        order = np.argsort(ss)[:100]
        top = pd.DataFrame(pars[order], columns=LABELS)
        top["filename"] = [names[k] for k in order]
        top["rmse"] = np.sqrt(ss[order] / len(y))
        top["shift_A"] = shifts[shiftids[order, j]]
        top.to_csv(sub / "top100_grid_models.csv", index=False)
        # Near-optimal set is a residual-RMSE sensitivity diagnostic, not CI.
        similar = ss <= ss[best] * 1.05 + len(y) * 1e-8
        warnings = [
            "no_observed_error_column",
            "rebinned_pixels_correlated",
            "single_HeI_MgII_window",
            "grid_parameters_may_be_degenerate",
        ]
        if len(w) < 261:
            warnings.append("partial_window_HeI_only")
        if abs(shift) >= 1.99:
            warnings.append("shift_at_search_boundary")
        if abs(c) >= 0.02999 or abs(b) >= 0.02999:
            warnings.append("continuum_at_bound")
        bounds = [
            LABELS[k]
            for k in range(8)
            if pars[best, k] in [pars[:, k].min(), pars[:, k].max()]
        ]
        if bounds:
            warnings.append("global_grid_boundary:" + ",".join(bounds))
        lag = (
            float(np.corrcoef(residual[:-1], residual[1:])[0, 1])
            if np.std(residual[:-1]) and np.std(residual[1:])
            else None
        )
        if lag is None:
            warnings.append("undefined_lag1_assumed_zero_for_advi")
        row = {
            "star": star,
            "status": "discrete_reference_provisional",
            "best_model": names[best],
            **dict(zip(LABELS, pars[best].tolist())),
            "rmse": rms,
            "max_abs_residual": float(np.max(np.abs(residual))),
            "n_points": len(y),
            "wavelength_start_A": float(w[0]),
            "wavelength_end_A": float(w[-1]),
            "shift_A": shift,
            "continuum_offset": c,
            "continuum_slope": b,
            "high_frequency_noise_proxy": noise,
            "residual_lag1": lag,
            "near_optimal_grid_count": int(similar.sum()),
            "warnings": ";".join(warnings),
        }
        for k, label in enumerate(LABELS):
            row[label + "_near_min"] = float(pars[similar, k].min())
            row[label + "_near_max"] = float(pars[similar, k].max())
        pd.DataFrame(
            {
                "wavelength_A": w,
                "observed": y,
                "synthetic": raw,
                "fitted": fitted,
                "residual": residual,
            }
        ).to_csv(sub / "fit_spectrum.csv", index=False)
        fig, axes = plt.subplots(
            2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )
        axes[0].plot(w, y, label="Observed", lw=1.5)
        axes[0].plot(w, fitted, label="Best physical grid + continuum", lw=1)
        axes[0].set_ylabel("Normalized flux")
        axes[0].legend()
        axes[0].set_title(f"{star} | RMSE={rms:.5f} | shift={shift:+.1f} A")
        axes[1].plot(w, residual, color="black", lw=1)
        axes[1].axhline(0, color="gray")
        axes[1].set_ylabel("Residual")
        axes[1].set_xlabel("Wavelength (A)")
        fig.tight_layout()
        fig.savefig(sub / "fit.png", dpi=140)
        plt.close(fig)
        if model:
            print(f"ADVI {j + 1}/{len(stars)} {star}", flush=True)
            try:
                detail = fit_advi(
                    model,
                    sub,
                    pars,
                    matrix,
                    gw,
                    w,
                    y,
                    best,
                    shift,
                    sigma,
                    float(np.clip(lag or 0.0, 0, 0.95)),
                )
                row["advi_status"] = detail["status"]
                row["emulator_holdout_rmse"] = detail["heldout_emulator_rmse"]
                row["advi_rmse"] = detail.get("advi_spectrum_rmse")
                row["advi_fixed_local_parameters"] = ";".join(
                    detail.get("fixed_local_parameters", [])
                )
                row["advi_residual_AR1_rho"] = detail.get("residual_AR1_rho")
                for label, value in detail.get("median", {}).items():
                    row["advi_" + label] = value
                for quantile in ["q16", "q84"]:
                    for label, value in detail.get(quantile, {}).items():
                        row["advi_" + label + "_" + quantile] = value
            except Exception as e:
                row["advi_status"] = "failed"
                dump(
                    sub / "advi_diagnostics.json",
                    {
                        "status": "failed",
                        "error": str(e),
                        "traceback": traceback.format_exc(),
                    },
                )
        else:
            row["advi_status"] = "not_run"
        dump(sub / "result.json", row)
        rows.append(row)
        pd.DataFrame(rows + [i for i in issues if i["status"] == "input_error"]).to_csv(
            out / "consolidated_parameters.csv", index=False
        )
    dump(out / "input_problems.json", issues)
    dump(
        out / "run_manifest.json",
        {
            "method": "exhaustive grid profile least squares + independently validated local ADVI",
            "fitted_stars": len(rows),
            "input_errors": sum(i["status"] == "input_error" for i in issues),
            "input_warnings": sum(i["status"] != "input_error" for i in issues),
            "grid_models": len(names),
            "shift_step_A": 0.2,
            "continuum_bounds": [-0.03, 0.03],
            "common_window_A": [4462, 4488],
            "quality": "RMSE descriptive; reduced chi-square and calibrated credible intervals unavailable without observed errors",
            "ADVI": "fullrank; two seeds; physical mass/radius constraints; estimated AR1 correlation fixed in likelihood",
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )
    print("Completed:", len(rows), "fits;", len(issues), "input problems", flush=True)


if __name__ == "__main__":
    main()
