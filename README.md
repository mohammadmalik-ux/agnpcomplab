# AgNP-CompLab

Open-source toolkit for **quantitative analysis of routine nanoparticle characterization data**:
UV–Vis spectra, SEM images and agar-plate (inhibition-zone) photographs.

| Module | What it does |
|---|---|
| `agnpcomplab.optics` | Ag permittivity from the Johnson & Christy data (analytic Drude–Lorentz fit, Sehmi *et al.* 2017) or simple Drude; size correction; Mie theory; coupled-dipole approximation (CDA) for explicit aggregates; Maxwell-Garnett and Bruggeman effective media; aggregate generators (chain, DLA, dense packing); SPR visibility index *V*. |
| `agnpcomplab.sem` | Resolution-independent morphometry (all parameters in nm): scale-bar or field-of-view calibration, watershed segmentation of assemblies and subunits, texture spacing. |
| `agnpcomplab.zones` | Inhibition-zone measurement: dish and well detection, **perspective correction** (ellipse → circle), 360 radial profiles, robust diameter + IQR, *zone / low-confidence / no-zone* classification. |
| `agnpcomplab.synth` | Synthetic plates and SEM images with known ground truth (tilt, blur, noise, labels, JPEG). |
| `agnpcomplab.pipeline` | Analyse a whole sample from one JSON config file. |

## Install
```bash
pip install agnpcomplab            # from PyPI (after release)
pip install "agnpcomplab[gui]"     # with the graphical interface
pip install "git+https://github.com/mohammadmalik-ux/agnpcomplab"   # directly from GitHub
# or from a clone of this repository:
pip install -e ".[gui,test]"
```

## Use
```bash
agnpcomplab run data/sample_lemon/config.json -o results/lemon   # whole sample
agnpcomplab plate my_plate.jpg                                   # one plate photo
agnpcomplab sem my_sem.tif --fov-um 4.61 --kind assemblies       # one SEM image
agnpcomplab spectrum my_spectrum.csv --crystallite-nm 24         # UV–Vis assessment
agnpcomplab-gui                                                  # Streamlit web interface
```

### Adding your own sample
Copy `data/sample_lemon/config.json`, change the file names, scale-bar length/region (or `fov_um`)
and manual readings, then run `agnpcomplab run your_config.json`. For reliable sizes the objects
of interest should span **at least 8 pixels** (see benchmark below); use the full-resolution
instrument export (≥ 1024 × 1024 px) rather than screenshots.

## Reproduce the paper
```bash
python scripts/run_optics.py data/sample_lemon/uv_vis_measured.csv results/   # optics, CDA, EMA maps
python scripts/validate_literature.py results/      # 13 measured AgNP spectra (Paramelle et al. 2014)
python scripts/sensitivity.py results/              # parameter sensitivity (Table 3)
python scripts/run_benchmark.py results/ 60         # synthetic plates + SEM resolution
python scripts/benchmark_baselines.py results/      # comparison with ImageJ-type / Hough methods, SEM precision
python scripts/reproduce_paper.py results/ figures/ # figures
```
`data/literature/paramelle2014_tableS2.csv` holds the measured SPR peaks and HR-TEM sizes
used for independent validation (Paramelle *et al.*, Analyst 2014, 139, 4855, Table S2).

## Validation (tests/)
* Mie solver: Bohren–Huffman benchmark (m = 1.5, x = 10 → Q_ext = 2.882).
* CDA single sphere = Mie dipole to machine precision.
* J&C permittivity fit reproduces the tabulated *k* within 2 % (1.5–3.5 eV).
* Bruggeman limits; zone and SEM accuracy on synthetic ground truth; perspective correction reduces the mean error.

Run `pytest -q`.

## Cite
See `CITATION.cff`. Archived on Zenodo: DOI to be added on first release.

## Licence
MIT
