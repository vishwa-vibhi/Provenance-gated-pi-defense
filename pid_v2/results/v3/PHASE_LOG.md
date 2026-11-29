# v3 Phase Log

## Global Setup — 2026-10

### Environment
- Python 3.11.9 (64-bit) at C:\Users\gpvib\AppData\Local\Programs\Python\Python311\python.exe
- Using py -3.11 directly (system install); venv creation failed because OneDrive blocks symlinks.
- All v3 scripts use `py -3.11` explicitly so they are isolated from Anaconda's Python 3.14.
- Packages installed into Python 3.11 user site: scikit-learn, numpy, scipy, pandas, matplotlib, nltk
- torch/transformers: NOT installed (124 MB wheel, ~25 kB/s connection). Item 3 runs in fallback mode.

### Files created
- results/v3/ (directory)
- results/v3/scores/ (directory)
- figures/v3/ (directory)
- results/v3/PHASE_LOG.md (this file)
- results/v3/ENV.md
- results/v3/SOURCES.md

---

## run_v3.py completed
- Smoke=True
- Seeds=[0]  Bootstrap=50
- Files: item1_operating_points.json, item2_hardneg.json, item4_adaptive.json, item5_seeds.json
- Figures: seed_variance.png, item1_deployable_scatter.png, hardneg_fpr_by_category.png, adaptive_evasion_vs_queries.png
- SUMMARY_V3.md, CLAIMS_ALLOWED.md, ENV.md, SOURCES.md

## run_v3.py completed
- Smoke=True
- Seeds=[0]  Bootstrap=50
- Files: item1_operating_points.json, item2_hardneg.json, item4_adaptive.json, item5_seeds.json
- Figures: seed_variance.png, item1_deployable_scatter.png, hardneg_fpr_by_category.png, adaptive_evasion_vs_queries.png
- SUMMARY_V3.md, CLAIMS_ALLOWED.md, ENV.md, SOURCES.md

## run_v3.py completed
- Smoke=True
- Seeds=[0]  Bootstrap=50
- Files: item1_operating_points.json, item2_hardneg.json, item4_adaptive.json, item5_seeds.json
- Figures: seed_variance.png, item1_deployable_scatter.png, hardneg_fpr_by_category.png, adaptive_evasion_vs_queries.png
- SUMMARY_V3.md, CLAIMS_ALLOWED.md, ENV.md, SOURCES.md

## run_v3.py completed
- Smoke=False
- Seeds=[0, 1, 2, 3, 4]  Bootstrap=500
- Files: item1_operating_points.json, item2_hardneg.json, item4_adaptive.json, item5_seeds.json
- Figures: seed_variance.png, item1_deployable_scatter.png, hardneg_fpr_by_category.png, adaptive_evasion_vs_queries.png
- SUMMARY_V3.md, CLAIMS_ALLOWED.md, ENV.md, SOURCES.md
