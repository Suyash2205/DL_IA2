# IA2 Solar Panel Classifier (EfficientNetB0)

This project implements a simple, rubric-focused transfer-learning pipeline for 6-class solar panel defect classification.

## Dataset Path

- `e:\DL\Faulty_solar_panel`

## Run

```bash
python src/run_ia2_pipeline.py
```

This generates:
- Trained models in `outputs/models/`
- Metrics in `outputs/metrics/`
- Plots in `outputs/figures/`
- Report files in `report/`

## Report-Only Regeneration

If training is already complete and you only need report artifacts:

```bash
python src/run_ia2_pipeline.py --report-only
```
