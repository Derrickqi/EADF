# Entanglement-Aware Diagnostic Framework (EADF)

Research code and experimental results accompanying the manuscript:

**Group–Label Entanglement and the Limits of Linear Concept Erasure in Rumor Verification**

## Overview

EADF investigates when suppressing group-related information is compatible with veracity prediction in rumor benchmarks. It is a diagnostic framework rather than a new rumor classifier or erasure optimizer.

The framework combines benchmark overlap screening, group–label association analysis, controlled linear concept erasure, geometric diagnostics, and chance-calibrated evaluation. Its central distinction is between **nonconstant prediction, above-chance predictive accessibility, and transfer to unseen groups**.

### Main findings

- Under deterministic group labels and complete group-centroid equalization, unweighted multinomial logistic regression with positive L2 regularization and an unpenalized intercept admits a prior-only optimum.
- On overlap-screened Twitter15, this behavior persists across RoBERTa and BERTweet pipelines, including low-rank complete erasure.
- Nonlinear readouts exceed empirical chance references under duplicate-blocked random evaluation, including within a fixed observed collection provenance. Group-separated three-class experiments provide no robust above-chance evidence; four-class experiments retain limited positive associations.
- Seen-group identity probes and training-label permutation controls qualify the interpretation of residual predictive structure. They do not establish causal reliance on group identity.
- Official LEACE implementation comparisons highlight the need to verify centroid equalization. On PHEME, intervention utility depends on evaluation protocol and metric aggregation.

## Repository contents

```text
.
├── README.md
├── notebooks/                # source-only historical and final experiments
├── results/                  # aggregate tables and reported manifests
├── scripts/                  # chance calibration, verification, selected plots
├── figures/
│   ├── main/                 # current manuscript SVGs, including updated Fig. 2/3
│   ├── historical_supplementary/
│   └── source_data/
├── docs/                     # workspace dependencies and release checks
├── requirements.txt
├── environment-reported.json
└── SHA256SUMS.txt
```

This v1.0 candidate consolidates both historical and final-stage materials. Historical supplemental figures are explicitly separated from the current main numbering.

## Datasets

| Benchmark population | Samples | Role |
| --- | ---: | --- |
| PHEME | 2,402 | Partial group–label entanglement and cross-event evaluation |
| Twitter15-Clean | 1,314 | Four-class predictive and erasure experiments |
| Twitter15-Clean (rumor-only) | 940 | Three-class sensitivity analysis |
| CIKM-only | 771 | Fixed observed collection-provenance analysis |
| Twitter16-Clean | 290 | Structural audit only |

Data sources:

- [PHEME: Rumour Detection and Veracity Classification](https://figshare.com/articles/dataset/PHEME_dataset_for_Rumour_Detection_and_Veracity_Classification/6392078)
- [Twitter15/16 extended metadata (Rumor_RvNN)](https://github.com/majingCUHK/Rumor_RvNN/tree/master/resource)

The Clean designation refers to the specified ID, lexical-overlap and connected-component screening procedure; it does not guarantee semantic independence. Obtain the original datasets through their providers and comply with their access and redistribution terms. Instance-level prediction archives and split membership records are not included in the reproduction candidate and require authorized local access.

## Experimental workflow

| Stage | Purpose |
| --- | --- |
| 6C.0–6C.4 | Benchmark audit, shortcut diagnosis, provenance controls and erasure baselines |
| 9.1–9.3 | Readout, group-support and encoder sensitivity |
| 9.7A | Unified PHEME feature and evaluation pipeline |
| 9.7B+C | Provenance controls and repeated stochastic training seeds |
| 9.9A–C | Empirical chance baselines, chance-aware metrics and group bootstrap |
| 9.9D–F | Training-label permutations, seen-group identity probes and official LEACE comparison |
| 9.9G | Identity-probe convergence sensitivity |

### Environment

The original experiments were conducted in an AutoDL environment using frozen RoBERTa-base and BERTweet-base representations. The archived manifests report Python 3.12.3 (historical stages), NumPy 2.3.2, scikit-learn 1.9.0, PyTorch 2.8.0+cu128, Transformers 5.15.0, and concept-erasure 0.2.1 for the official-package comparison. These are recorded versions, not an independently tested dependency lockfile. Consult each stage manifest before reproducing its results.

BERTweet checkpoint revision: `b349c1243407b0dcffeabb2337497477286e27ab`.

### Reproduction procedure

1. Obtain authorized dataset files, encoder checkpoints and required historical caches/archives. Review `docs/WORKSPACE_DEPENDENCIES.md` and the notebook sources before running.
2. Set `EADF_WORKSPACE` to an absolute path to a disposable copy of your historical workspace (defaults to `/root/autodl-tmp` if unset). Retain the original partitions, feature caches and upstream result archives. Do not silently regenerate different partitions or overwrite archived outputs.
3. Run the Stage 9.7A and 9.7B+C notebooks to obtain the corresponding prediction archives.
4. Run chance calibration using the generated or authorized local archives:

```bash
python scripts/run_chance.py \
  --twitter /path/to/stage9_7bc_results.zip \
  --pheme /path/to/stage9_7a_results.zip \
  --out ./chance_calibration_results \
  --repeats 1000 \
  --bootstrap 2000 \
  --seed 9901
```

5. Run Stage 9.9D–F with `concept-erasure==0.2.1`, followed by Stage 9.9G. Retain the required historical prediction archives and feature fingerprints. The later CPU notebooks use two workers and four BLAS threads to preserve the previously checked numerical configuration.

The chance-calibration command analyzes existing predictions; it does not retrain the encoders or classifiers. The notebooks retain historical local dependencies and may require path adaptation.

## Results and interpretation

The aggregate CSV files and stage manifests document the reported experiments. Primary measures include pooled macro-F1, group-weighted macro-F1, balanced accuracy, adjusted balanced accuracy and Matthews correlation coefficient. Chance calibration includes uniform and training-prior random references, prediction permutations and synchronized group-level resampling of fixed out-of-fold predictions.

Repeated seeds share examples and are not independent replications. Bootstrap intervals do not incorporate retraining uncertainty or multiple-comparison correction. Ten training-label permutations provide descriptive controls rather than high-resolution significance tests. Complete centroid equalization does not imply statistical independence or universal removal of nonlinear information.

## Reproducibility and availability

This repository provides the research code, experimental notebooks, aggregate results, scientific figures, and verification utilities accompanying the manuscript.

The archived materials document the reported experimental configurations and support selected aggregate checks and figure regeneration. Complete reproduction of the training pipeline requires authorized access to the original datasets, pretrained encoder checkpoints, and intermediate experimental artifacts.

Full end-to-end reproduction in a fresh computational environment has not yet been independently verified.

## Citation

If you use this work, please cite the accompanying manuscript by its title, **Group–Label Entanglement and the Limits of Linear Concept Erasure in Rumor Verification**. A formal bibliographic entry will be added when publication metadata are available.

## Licensing

Dataset and pretrained-model rights remain with their respective providers. No code license is asserted until the rights holders confirm the applicable terms.

## Local setup and aggregate checks

```bash
python -m venv .venv
source .venv/bin/activate
# Lightweight figure and aggregate checks (no GPU or raw data)
python -m pip install -r requirements-figures.txt
python scripts/verify_release.py
python scripts/generate_chance_figures.py
```

The plotting script regenerates Figures 7–9 only, into `generated_figures/` without overwriting the supplied artwork. Figures 2 and 3 have standalone HTML/SVG sources. Other historical figures are provided as editable SVGs; complete regeneration code for those figures is not supplied.

For training, install PyTorch for your CUDA environment separately, then review `requirements.txt` and recorded manifests before installing additional packages. Set `EADF_WORKSPACE` **before launching Jupyter**. The dependency list is not a lockfile. See `docs/WORKSPACE_DEPENDENCIES.md`.

The local release check validates archive checksums and selected aggregate relationships, not underlying prediction correctness or training reproduction.
