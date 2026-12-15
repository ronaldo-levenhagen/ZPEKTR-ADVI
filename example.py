"""Generate artificial absorption lines for a CLI smoke test."""

from pathlib import Path

import numpy as np


def generate(root):
    root.mkdir(parents=True)
    grid = root / "grid"
    grid.mkdir()
    star = root / "observations" / "Jdemo"
    star.mkdir(parents=True)
    w = np.linspace(4455, 4496, 411)
    names = []
    for i in range(30):
        name = f"zpk-t{15000 + i * 100}g4.0m4.0r3.31i45o0.5v2a0.1.dat"
        names.append(name)
        flux = 1 - (0.1 + i * 0.005) * np.exp(-(((w - 4471.5) / 1.2) ** 2))
        np.savetxt(grid / name, np.column_stack((w, flux)))
        if i == 15:
            noise = np.random.default_rng(42).normal(0, 0.001, len(w))
            np.savetxt(star / "Jdemo.dat", np.column_stack((w, flux + noise)))
    (root / "models.txt").write_text("\n".join(names) + "\n")


if __name__ == "__main__":
    generate(Path("demo"))
