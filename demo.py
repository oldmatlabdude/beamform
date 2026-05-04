"""Beamforming simulator demo.

Demonstrates two scenarios:
  1. Well-separated targets — all methods should resolve both clearly.
  2. Closely-spaced targets — highlights the resolution advantage of
     MVDR, MUSIC, and ESPRIT over CBF.

Run:
    python demo.py
"""
import matplotlib
matplotlib.use("Agg")   # headless-safe; change to "TkAgg" or "Qt5Agg" for interactive

import matplotlib.pyplot as plt
from beamform import BeamformSimulator


# ---------------------------------------------------------------------------
# Scenario 1: well-separated targets
# ---------------------------------------------------------------------------

print("Running scenario 1: well-separated targets …")
sim = BeamformSimulator(
    n_elements=16,
    n_snapshots=200,
    diagonal_loading=0.01,
    seed=42,
)
sim.add_target(bearing_deg=30.0, snr_db=10.0, label="Target A")
sim.add_target(bearing_deg=-20.0, snr_db=5.0, label="Target B")

result1 = sim.run(methods=["cbf", "mvdr", "music", "minimum_norm", "esprit"])

fig1 = sim.plot(result1, db_range=40)
fig1.savefig("demo_separated.png", dpi=150, bbox_inches="tight")
print("  saved → demo_separated.png")

fig_csdm = sim.plot_csdm(result1)
fig_csdm.savefig("demo_csdm.png", dpi=150, bbox_inches="tight")
print("  saved → demo_csdm.png")

if result1.esprit:
    print(f"  ESPRIT estimates: {result1.esprit.bearings_deg}")

# ---------------------------------------------------------------------------
# Scenario 2: closely-spaced targets (resolution stress test)
# ---------------------------------------------------------------------------

print("\nRunning scenario 2: closely-spaced targets …")
sim2 = BeamformSimulator(
    n_elements=16,
    n_snapshots=500,
    diagonal_loading=0.01,
    seed=7,
)
sim2.add_target(bearing_deg=10.0, snr_db=15.0, label="Target 1")
sim2.add_target(bearing_deg=16.0, snr_db=15.0, label="Target 2")

result2 = sim2.run(methods=["cbf", "mvdr", "music", "minimum_norm", "esprit"])

fig2 = sim2.plot(result2, db_range=40)
fig2.savefig("demo_close.png", dpi=150, bbox_inches="tight")
print("  saved → demo_close.png")

if result2.esprit:
    print(f"  ESPRIT estimates: {result2.esprit.bearings_deg}")

# ---------------------------------------------------------------------------
# Scenario 3: snapshot-starved MVDR vs. diagonal loading
# ---------------------------------------------------------------------------

print("\nRunning scenario 3: snapshot-starved (K = M = 16) …")
sim_noload = BeamformSimulator(n_elements=16, n_snapshots=16, diagonal_loading=0.0, seed=0)
sim_load   = BeamformSimulator(n_elements=16, n_snapshots=16, diagonal_loading=0.1, seed=0)
for s in (sim_noload, sim_load):
    s.add_target(bearing_deg=25.0, snr_db=10.0)

res_noload = sim_noload.run(methods=["cbf", "mvdr"])
res_load   = sim_load.run(methods=["cbf", "mvdr"])

fig3, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True, sharey="row")
titles = [
    ("CBF (no load)", "CBF (diag load = 0.1)"),
    ("MVDR (no load)", "MVDR (diag load = 0.1)"),
]
data_pairs = [
    (res_noload.spectra[0], res_load.spectra[0]),   # CBF
    (res_noload.spectra[1], res_load.spectra[1]),   # MVDR
]
for row, (specs, ttls) in enumerate(zip(data_pairs, titles)):
    for col, (spec, ttl) in enumerate(zip(specs, ttls)):
        ax = axes[row, col]
        ax.plot(spec.scan_angles, spec.power_db, lw=1.5, color="steelblue")
        ax.axvline(25.0, color="crimson", ls="--", lw=1.2, label="truth 25°")
        ax.set_xlim(-90, 90)
        ax.set_ylim(-40, 3)
        ax.set_title(ttl)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

for ax in axes[1]:
    ax.set_xlabel("Bearing (°)")
for ax in axes[:, 0]:
    ax.set_ylabel("Power (dB re peak)")

fig3.suptitle("Snapshot-starved (K = M = 16): effect of diagonal loading", fontsize=11)
fig3.tight_layout()
fig3.savefig("demo_loading.png", dpi=150, bbox_inches="tight")
print("  saved → demo_loading.png")

print("\nDone.  Output files: demo_separated.png, demo_csdm.png, demo_close.png, demo_loading.png")
