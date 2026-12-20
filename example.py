# -*- coding: utf-8 -*-
"""Rainflow counting and fatigue damage with fatpack.

Generates a random stress history, extracts the rainflow cycles, and
compares the stress range spectrum with an endurance curve. The figure is
saved as `example.png` (the one shown in the README). Requires matplotlib.
"""
import numpy as np
import matplotlib.pyplot as plt
import fatpack

np.random.seed(10)

# Generate a stress history [MPa]
y = np.random.normal(size=100000) * 25.

# Find reversals (peaks and valleys), extract cycles and residue (open cycle
# sequence), process and extract closed cycles from residue.
reversals, reversals_ix = fatpack.find_reversals(y)
cycles, residue = fatpack.find_rainflow_cycles(reversals)
processed_residue = fatpack.concatenate_reversals(residue, residue)
cycles_residue, _ = fatpack.find_rainflow_cycles(processed_residue)
cycles_total = np.concatenate((cycles, cycles_residue))

# Find the rainflow ranges from the cycles
ranges = np.abs(cycles_total[:, 1] - cycles_total[:, 0])

# alternatively the rainflow ranges can be obtained from the signal directly
# by the wrapper function `find_rainflow_ranges`, i.e
# ranges = fatpack.find_rainflow_ranges(y)

# Endurance curve (EN 1993-1-9) for detail category 90 MPa, and the fatigue
# damage by Miner's linear damage summation rule.
curve = fatpack.TriLinearEnduranceCurve(90.)
damage = curve.find_miner_sum(ranges)

# Figure
ink, accent = "#111111", "#e4572e"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "legend.frameon": False,
})

fig = plt.figure(figsize=(9., 6.4), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=[1., 1.6])

# Stress history with reversals
ax = fig.add_subplot(gs[0, :])
ax.plot(y, color=ink, lw=1.)
ax.plot(reversals_ix, y[reversals_ix], "o", ms=4.5, mfc="white", mec=accent,
        mew=1.2, label="Reversals")
ax.set(title="Stress history", xlabel="Sample", ylabel="Stress [MPa]",
       xlim=(400, 500))
ax.legend(loc="upper right")

# Rainflow matrix of the total cycle count
ax = fig.add_subplot(gs[1, 0])
bins = np.linspace(cycles_total.min(), cycles_total.max(), 33)
rfcmat = fatpack.find_rainflow_matrix(cycles_total, bins, bins)
rfcmat = np.ma.masked_equal(rfcmat, 0)
X, Y = np.meshgrid(bins, bins, indexing="ij")
C = ax.pcolormesh(X, Y, rfcmat, cmap="magma_r")
ax.set(title="Rainflow matrix", xlabel="From [MPa]", ylabel="To [MPa]",
       aspect="equal")
ax.grid(False)
fig.colorbar(C, ax=ax, label="Cycles", shrink=0.85)

# Stress range spectrum against the endurance curve
ax = fig.add_subplot(gs[1, 1])
N = np.logspace(3, 9, 200)
ax.loglog(N, curve.get_stress(N), color=ink, lw=1.6,
          label="Endurance curve, $\\Delta\\sigma_C$ = 90 MPa")
S = np.sort(ranges)[::-1]
ax.loglog(np.arange(1, S.size + 1), S, color=accent, lw=1.6,
          label="Rainflow range spectrum")
ax.set(title="Spectrum and endurance curve", xlabel="Number of cycles",
       ylabel="Stress range [MPa]", xlim=(1., 1e9), ylim=(10., 1000.))
ax.grid(which="minor", color="#f3f3f3", lw=0.4)
ax.legend(loc="lower left")
ax.text(0.97, 0.95, f"Miner sum, D = {damage:.1e}", transform=ax.transAxes,
        ha="right", va="top")

fig.savefig("example.png", dpi=150)
plt.show()
