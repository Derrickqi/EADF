# Entanglement-Aware Diagnostic Framework (EADF)

Research release candidate for **Group–Label Entanglement and the Limits of Linear Concept Erasure in Rumor Verification**.

**Status: not yet public; not a fully self-contained training environment.** Review authorship, institutional requirements, third-party code and dataset terms before publication. No DOI or license is asserted.

## Contents
- `notebooks/`: source-only copies of the original experiment notebooks (outputs stripped). They retain historical AutoDL paths and dependencies.
- `results/`: selected aggregate results from the original archives; no tweet text, tweet IDs, account/group identifiers or split membership files intentionally included. Review before release.
- `figures/`: editable SVGs from Stage 9.4; final manuscript numbering may differ.
- `scripts/verify_stage9_metrics.py`: independently recomputes pooled and inverse-group-size-weighted macro-F1 from the original Stage 9 prediction archives.
- `environment-reported.json`: versions reported by the original manifests, not a tested lockfile.

## Experiment map
| Stage | Purpose |
|---|---|
| 6C.0–6C.2 | PHEME diagnostics and selective interventions |
| 6C.3a–6C.3b | Dataset compatibility and overlap auditing |
| 6C.3c–6C.3d | Twitter shortcut and provenance diagnostics |
| 6C.4a–6C.4b | Prediction audit and established erasure controls |
| 9.1–9.3 | Readout, group support and encoder sensitivity |

## Metric verification (requires authorized local archives)
```sh
python -m pip install -r requirements-audit.txt
python scripts/verify_stage9_metrics.py /path/to/EADF_restricted_local/results
```
The verification does not retrain models or independently establish split validity. It uses the saved label and prediction records. Fixed label coverage is assumed within pooled configurations.

## Training reproduction
Run the historical notebooks in an isolated copy of the original AutoDL environment. They assume `/root/autodl-tmp`, locally acquired PHEME and Twitter15/16 files, RoBERTa weights, a historical FP16 PHEME node-feature cache, and previous stage result directories. The exact historical feature-cache producer and upstream inputs must be confirmed before claiming end-to-end reproducibility. Stage 9.3 uses `vinai/bertweet-base` revision `b349c1243407b0dcffeabb2337497477286e27ab`; do not silently substitute checkpoints. Network or local-cache setup may be required. Do not overwrite archived results when rerunning. Stage 6C.0 and 6C.4b are distinct protocols, and Stage 9.2 repeats the size-one Stage 9.1 results. Seeds and overlapping subsets are not independent replications.

## Data access and licensing
Obtain datasets from their original providers and follow applicable access and redistribution terms. The private companion archive contains original results including identifiers and group membership, which must not be published without clearance. No original tweets, model weights or feature caches are distributed here. Confirm a code license with all rights holders before adding a LICENSE. Review notebooks for paths, attribution and confidential details before uploading. No public repository or DOI has been created.
