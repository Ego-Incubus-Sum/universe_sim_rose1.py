# Pascal's Relativity — simulations

Code behind the Pascal's Relativity preprints by Pascal Stamatov.

- **Latest paper (4.1):** *The Penrose Stress Test and the Rose Filter Theorem* — https://doi.org/10.5281/zenodo.24986588
- **All versions:** https://doi.org/10.5281/zenodo.24534539
- **Website:** https://pascalsrelativity.com

## Files

| File | What it does | Paper |
|---|---|---|
| `rose_filter_sim.py` | **Main 4.1 simulation.** Einstein–Cartan (spin-torsion) collapse with shear. Checks the Rose Filter Theorem: bounce if and only if R < 1, bounce scale, and post-bounce smoothing (shear fraction ∝ a⁻²). Adaptive integrator with a constraint "tear detector". | 4.1 |
| `bounce_check_v42.py` | First quick check of the Rose Filter Theorem (fixed-step; superseded by `rose_filter_sim.py`). | 4.1 |
| `universe_sim.py` | Earlier modular simulation: A (does the universe collapse inward?), B (loop-quantum-cosmology bounce with a tear detector), C (Smolin-style lineage of daughter universes). | 1.0–4.0 |
| `universe_sim_rose.py` | Rose-shaped (mirrored) views of the `universe_sim.py` results. Run `universe_sim.py` first. | 1.0–4.0 |
| `bounce_check.py` | Hubble-radius check, flat ΛCDM check, and a loop-quantum-cosmology toy bounce. | 1.0–4.0 |

Note: the bounce in `universe_sim.py` and `bounce_check.py` uses loop quantum cosmology. Version 4.1 uses Einstein–Cartan torsion instead; `rose_filter_sim.py` is the simulation that matches the 4.1 paper.

## Running

```
pip install numpy scipy matplotlib
python rose_filter_sim.py
```

`rose_filter_sim.py` saves its plot to the current folder (set the `PR_OUT` environment variable to change it). The older scripts save to `/mnt/user-data/outputs/`: change that path near the top of each file (and at the bottom of `bounce_check.py`) to a folder on your machine.

## Status

Preprint, not peer reviewed. Please try to break it: issues and corrections are welcome.
