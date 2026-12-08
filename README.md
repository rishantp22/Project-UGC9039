# The Optical Rotation Curve and Enclosed Dynamical Mass of UGC 9039

**Rishant Prakash · AST 5765 · University of Central Florida**

This project measures the rotation of the edge-on spiral galaxy UGC 9039 from long-slit optical spectra taken with the Palomar 5 m telescope. The analysis calibrates the detector images, corrects for sky emission and instrumental shifts, and uses cross-correlation to measure the gas velocity along the galaxy’s major axis.

[Read the paper](paper.pdf) · [View the rotation curve](figures/08_rotation_curve.pdf) · [View the enclosed mass profile](figures/13_mass_report.pdf)

## Results

| Measurement | Result |
|---|---:|
| Spatial bins retained | 31 of 48 |
| Adopted distance | 150.75 Mpc |
| Mean outer rotation speed | 258.9 ± 8.6 km/s |
| Farthest measured radius | 27.36 kpc |
| Enclosed dynamical mass at 27.36 kpc | (4.25 ± 1.06) × 10¹¹ solar masses |

The rotation speed rises near the center and stays approximately constant farther out. A flat curve fits the outer measurements better than a Keplerian decline. The result supports an extended mass distribution consistent with a dark matter halo. Estimating a dark matter fraction would require an independent model of the galaxy’s stars and gas.

## Run the analysis

Use a Python 3 environment with NumPy, SciPy, Astropy, and Matplotlib installed. From the repository root, run:

```bash
chmod +x ./project_prakash.py
./project_prakash.py > out 2>&1
```

The script runs the numerical tests, reduces the FITS observations, and regenerates the figures and measurements. Progress and errors are written to `out`. The numerical summary is saved to `products/results.json`.

## Repository contents

| File or folder | Purpose |
|---|---|
| `project_prakash.py` | Main analysis, organized by the numbered project steps |
| `spectroscopy.py` | Reusable routines for interpolation, cross-correlation, line fitting, and uncertainty propagation |
| `test_methods.py` | Numerical tests using known inputs |
| `data/` | Original galaxy, calibration lamp, bias, and flat FITS frames |
| `reference/` | Wavelength calibration references and source URLs |
| `figures/` | Diagnostic and results plots in PDF and PNG formats |
| `paper.pdf` | Final report with methods, uncertainty derivations, and interpretation |
| `0-ast5765-prakash.log` | Project work log |
| `AI-prompts-ast5765-prakash.log` | Record of AI assistance |
| `project-prakash-prob25-gitlog.txt` | Exported Git history for the main analysis script |
