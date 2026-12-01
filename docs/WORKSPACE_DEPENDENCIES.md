# Workspace dependencies

These are extracted source lines, not a complete dependency resolution. Review the notebooks for every required input. Use a disposable copy of the historical workspace; some notebooks overwrite their own output archives.

## drweibo_stage6c3a_dataset_compatibility_audit.ipynb
```python
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
DATA = ROOT / 'DRWeibo' / 'drweibo_full.jsonl'
OUT = ROOT / 'experiment_results/full_model_v3/stage6c3a_drweibo_audit'
    for folder in [ROOT/'DRWeibo',ROOT/'chinese_roberta_wwm_ext',ROOT/'drweibo_ssee_ablation_multiseed_safe4090',ROOT/'experiment_results/drweibo_early_windows']:
archive = OUT/'stage6c3a_results.zip'
```

## pheme_stage6c0_research_hypothesis_audit_3080ti.ipynb
```python
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
SOURCE_DIR=ROOT/'experiment_results'/'full_model_v3'/'stage6b2_representation_diagnosis_seed42_v2_fixed'
OUT_DIR=ROOT/'experiment_results'/'full_model_v3'/'stage6c0_hypothesis_audit'
all_samples=[json.loads(line) for line in (ROOT/'PHEME'/'pheme_full.jsonl').open() if line.strip()]
    ROOT / "experiment_results" / "full_model_v3"
root_events = recover_root_events(ROOT / "all-rnr-annotated-threads", EXPECTED_EVENTS)
zip_path=OUT_DIR/'stage6c0_results.zip'
```

## pheme_stage6c1_shortcut_intervention_3080ti.ipynb
```python
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
SOURCE_DIR=ROOT/'experiment_results'/'full_model_v3'/'stage6b2_representation_diagnosis_seed42_v2_fixed'
OUT_DIR=ROOT/'experiment_results'/'full_model_v3'/'stage6c1_shortcut_audit'
all_samples=[json.loads(line) for line in (ROOT/'PHEME'/'pheme_full.jsonl').open() if line.strip()]
    ROOT / "experiment_results" / "full_model_v3"
root_events = recover_root_events(ROOT / "all-rnr-annotated-threads", EXPECTED_EVENTS)
enc_path=ROOT/'roberta_base'; tok=RobertaTokenizer.from_pretrained(str(enc_path)); enc=RobertaModel.from_pretrained(str(enc_path)).to(DEVICE).eval()
archive=OUT_DIR/'stage6c1_results.zip'
```

## pheme_stage6c2_selective_decoupling_robustness_3080ti.ipynb
```python
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
SOURCE_DIR=ROOT/'experiment_results'/'full_model_v3'/'stage6b2_representation_diagnosis_seed42_v2_fixed'
OUT_DIR=ROOT/'experiment_results'/'full_model_v3'/'stage6c2_decoupling_robustness'
all_samples=[json.loads(line) for line in (ROOT/'PHEME'/'pheme_full.jsonl').open() if line.strip()]
    ROOT / "experiment_results" / "full_model_v3"
root_events = recover_root_events(ROOT / "all-rnr-annotated-threads", EXPECTED_EVENTS)
enc_path=ROOT/'roberta_base'; tok=RobertaTokenizer.from_pretrained(str(enc_path)); enc=RobertaModel.from_pretrained(str(enc_path)).to(DEVICE).eval()
archive=OUT_DIR/'stage6c2_results.zip'
```

## stage6c4b_established_erasure_baselines_3080ti.ipynb
```python
ROOT=Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve(); MAIN=ROOT/'experiment_results/full_model_v3'
FINAL=MAIN/'stage6c4b_erasure_baselines'; FINAL.mkdir(parents=True,exist_ok=True)
(FINAL/'stage6c4b_results.zip').unlink(missing_ok=True)
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
SOURCE_DIR=ROOT/'experiment_results'/'full_model_v3'/'stage6b2_representation_diagnosis_seed42_v2_fixed'
all_samples=[json.loads(line) for line in (ROOT/'PHEME'/'pheme_full.jsonl').open() if line.strip()]
    ROOT / "experiment_results" / "full_model_v3"
root_events = recover_root_events(ROOT / "all-rnr-annotated-threads", EXPECTED_EVENTS)
enc_path=ROOT/'roberta_base'; tok=RobertaTokenizer.from_pretrained(str(enc_path)); enc=RobertaModel.from_pretrained(str(enc_path)).to(DEVICE).eval()
hist=MAIN/'stage6c1_shortcut_audit'/'predictions.csv'
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
PREV = ROOT/'experiment_results/full_model_v3/stage6c3c_external_validation'
    base=ROOT/ds
pheme_path=ROOT/'PHEME/pheme_full.jsonl'; pheme=[]; pheme_ok=False
tok=RobertaTokenizer.from_pretrained(str(ROOT/'roberta_base'),local_files_only=True)
enc=RobertaModel.from_pretrained(str(ROOT/'roberta_base'),local_files_only=True).to(DEVICE).eval()
path=FINAL/'stage6c4b_results.zip'
```

## stage9_1_nonlinear_readout_3080ti.ipynb
```python
ROOT=Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve(); MAIN=ROOT/'experiment_results/full_model_v3'
FINAL=MAIN/'stage9_1_nonlinear_readout'; FINAL.mkdir(parents=True,exist_ok=True)
(FINAL/'stage9_1_results.zip').unlink(missing_ok=True)
HIST=MAIN/'stage6c4b_erasure_baselines'
    with zipfile.ZipFile(HIST/'stage6c4b_results.zip') as f:
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
SOURCE_DIR=ROOT/'experiment_results'/'full_model_v3'/'stage6b2_representation_diagnosis_seed42_v2_fixed'
all_samples=[json.loads(line) for line in (ROOT/'PHEME'/'pheme_full.jsonl').open() if line.strip()]
    ROOT / "experiment_results" / "full_model_v3"
root_events = recover_root_events(ROOT / "all-rnr-annotated-threads", EXPECTED_EVENTS)
enc_path=ROOT/'roberta_base'; tok=RobertaTokenizer.from_pretrained(str(enc_path)); enc=RobertaModel.from_pretrained(str(enc_path)).to(DEVICE).eval()
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
PREV = ROOT/'experiment_results/full_model_v3/stage6c3c_external_validation'
    base=ROOT/ds
pheme_path=ROOT/'PHEME/pheme_full.jsonl'; pheme=[]; pheme_ok=False
tok=RobertaTokenizer.from_pretrained(str(ROOT/'roberta_base'),local_files_only=True)
enc=RobertaModel.from_pretrained(str(ROOT/'roberta_base'),local_files_only=True).to(DEVICE).eval()
path=FINAL/'stage9_1_results.zip'
```

## stage9_2_group_size_sensitivity_3080ti.ipynb
```python
ROOT=Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve(); MAIN=ROOT/'experiment_results/full_model_v3'
FINAL=MAIN/'stage9_2_group_size_sensitivity'; FINAL.mkdir(parents=True,exist_ok=True)
(FINAL/'stage9_2_results.zip').unlink(missing_ok=True)
HIST=MAIN/'stage6c4b_erasure_baselines'
HIST91=MAIN/'stage9_1_nonlinear_readout'
    with zipfile.ZipFile(HIST91/'stage9_1_results.zip') as z:
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
PREV = ROOT/'experiment_results/full_model_v3/stage6c3c_external_validation'
    base=ROOT/ds
pheme_path=ROOT/'PHEME/pheme_full.jsonl'; pheme=[]; pheme_ok=False
tok=RobertaTokenizer.from_pretrained(str(ROOT/'roberta_base'),local_files_only=True)
enc=RobertaModel.from_pretrained(str(ROOT/'roberta_base'),local_files_only=True).to(DEVICE).eval()
path=FINAL/'stage9_2_results.zip'
```

## stage9_3_encoder_robustness_3080ti.ipynb
```python
ROOT=Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve(); MAIN=ROOT/'experiment_results/full_model_v3'
FINAL=MAIN/'stage9_3_encoder_robustness'; FINAL.mkdir(parents=True,exist_ok=True)
(FINAL/'stage9_3_results.zip').unlink(missing_ok=True)
HIST=MAIN/'stage6c4b_erasure_baselines'
    with zipfile.ZipFile(MAIN/stage/archive) as z:
ref91=read_zip('stage9_1_nonlinear_readout','stage9_1_results.zip','predictions.csv')
ref92=read_zip('stage9_2_group_size_sensitivity','stage9_2_results.zip','predictions.csv')
sp91=read_zip('stage9_1_nonlinear_readout','stage9_1_results.zip','splits.csv')
sp92=read_zip('stage9_2_group_size_sensitivity','stage9_2_results.zip','splits.csv')
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
PREV = ROOT/'experiment_results/full_model_v3/stage6c3c_external_validation'
    base=ROOT/ds
pheme_path=ROOT/'PHEME/pheme_full.jsonl'; pheme=[]; pheme_ok=False
all_samples=[json.loads(line) for line in (ROOT/'PHEME/pheme_full.jsonl').open(encoding='utf-8-sig') if line.strip()]
root_events = recover_root_events(ROOT / "all-rnr-annotated-threads", EXPECTED_EVENTS)
MODEL_DIR=ROOT/'bertweet_base_stage93'
path=FINAL/'stage9_3_results.zip'
```

## stage9_7a_unified_pheme_3080ti.ipynb
```python
ROOT=Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve(); MAIN=ROOT/'experiment_results/full_model_v3'
OUT=MAIN/'stage9_7a_unified_pheme'; OUT.mkdir(parents=True,exist_ok=True)
(OUT/'stage9_7a_results.zip').unlink(missing_ok=True)
all_samples=[json.loads(s) for s in (ROOT/'PHEME/pheme_full.jsonl').open() if s.strip()]
root_events = recover_root_events(ROOT / "all-rnr-annotated-threads", EXPECTED_EVENTS)
    candidates=list(MAIN.glob('**/'+stage+'_results.zip'))+list(ROOT.glob(stage+'_results.zip'))
cache_path=MAIN/'stage6a5c_gacl_unified_loeo_seed42/pheme_roberta_node_embeddings_fp16.pt'
model_dir=ROOT/'roberta_base'; tok=RobertaTokenizer.from_pretrained(str(model_dir),local_files_only=True)
path=OUT/'stage9_7a_results.zip'
```

## stage9_7bc_optimized_10cpu_3080ti.ipynb
```python
ROOT=Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve(); MAIN=ROOT/'experiment_results/full_model_v3'
FINAL=MAIN/'stage9_7bc_provenance_initialization_optimized'; FINAL.mkdir(parents=True,exist_ok=True)
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
PREV = ROOT/'experiment_results/full_model_v3/stage6c3c_external_validation'
    base=ROOT/ds
pheme_path=ROOT/'PHEME/pheme_full.jsonl'; pheme=[]; pheme_ok=False
with zipfile.ZipFile(MAIN/'stage9_3_encoder_robustness/stage9_3_results.zip') as zz:
    path=ROOT/('roberta_base' if encoder=='roberta' else 'bertweet_base_stage93')
def filename(enc,meta): return CHECKDIR/('%s_%s_%s_%s_%s.zip'%(enc,meta['population'],meta['protocol'],meta['seed'],meta['fold']))
for enc,stage,archive in [('roberta','stage9_1_nonlinear_readout','stage9_1_results.zip'),('bertweet','stage9_3_encoder_robustness','stage9_3_results.zip')]:
    with zipfile.ZipFile(MAIN/stage/archive) as zz: h=pd.read_csv(zz.open('predictions.csv'),dtype={'id':str,'label':str,'prediction':str})
path=FINAL/'stage9_7bc_results.zip'
```

## stage9_9def_chance_probe_official_10cpu.ipynb
```python
ROOT=Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve(); MAIN=ROOT/'experiment_results/full_model_v3'
FINAL=MAIN/'stage9_9def_controls'; FINAL.mkdir(parents=True,exist_ok=True)
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
PREV = ROOT/'experiment_results/full_model_v3/stage6c3c_external_validation'
    base=ROOT/ds
pheme_path=ROOT/'PHEME/pheme_full.jsonl'; pheme=[]; pheme_ok=False
with zipfile.ZipFile(MAIN/'stage9_3_encoder_robustness/stage9_3_results.zip') as zz:
    path=ROOT/('roberta_base' if encoder=='roberta' else 'bertweet_base_stage93')
HIST=MAIN/'stage9_7bc_provenance_initialization_optimized/stage9_7bc_results.zip'
        path=CHECKDIR/('_'.join(str(m[k]) for k in ['encoder','population','protocol','seed','fold'])+'.zip')
out=FINAL/'stage9_9def_results.zip'
```

## stage9_9g_probe_convergence_10cpu.ipynb
```python
ROOT=Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve(); MAIN=ROOT/'experiment_results/full_model_v3'
FINAL=MAIN/'stage9_9g_probe_convergence'; FINAL.mkdir(parents=True,exist_ok=True)
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
PREV = ROOT/'experiment_results/full_model_v3/stage6c3c_external_validation'
    base=ROOT/ds
pheme_path=ROOT/'PHEME/pheme_full.jsonl'; pheme=[]; pheme_ok=False
with zipfile.ZipFile(MAIN/'stage9_3_encoder_robustness/stage9_3_results.zip') as zz:
    path=ROOT/('roberta_base' if encoder=='roberta' else 'bertweet_base_stage93')
HIST=MAIN/'stage9_9def_controls/stage9_9def_results.zip'
        path=CHECKDIR/('_'.join(str(m[k]) for k in ['encoder','population','seed','fold'])+'.zip')
out=FINAL/'stage9_9g_results.zip'
```

## twitter_stage6c3b_compatibility_independence_audit.ipynb
```python
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
OUT = ROOT/'experiment_results/full_model_v3/stage6c3b_twitter_audit'
    base=ROOT/ds
pheme_path=ROOT/'PHEME/pheme_full.jsonl'; pheme=[]; pheme_ok=False
zip_path=OUT/'stage6c3b_results.zip'
```

## twitter_stage6c3c_external_shortcut_validation_3080ti_v2_fixed.ipynb
```python
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
OUT = ROOT/'experiment_results/full_model_v3/stage6c3c_external_validation'
    base=ROOT/ds
pheme_path=ROOT/'PHEME/pheme_full.jsonl'; pheme=[]; pheme_ok=False
tok=RobertaTokenizer.from_pretrained(str(ROOT/'roberta_base'),local_files_only=True)
enc=RobertaModel.from_pretrained(str(ROOT/'roberta_base'),local_files_only=True).to(DEVICE).eval()
path=OUT/'stage6c3c_results.zip'
```

## twitter_stage6c3d_external_decoupling_provenance_3080ti.ipynb
```python
ROOT = Path(__import__("os").environ.get("EADF_WORKSPACE", "/root/autodl-tmp")).expanduser().resolve()
PREV = ROOT/'experiment_results/full_model_v3/stage6c3c_external_validation'
OUT = ROOT/'experiment_results/full_model_v3/stage6c3d_external_decoupling'
    base=ROOT/ds
pheme_path=ROOT/'PHEME/pheme_full.jsonl'; pheme=[]; pheme_ok=False
tok=RobertaTokenizer.from_pretrained(str(ROOT/'roberta_base'),local_files_only=True)
enc=RobertaModel.from_pretrained(str(ROOT/'roberta_base'),local_files_only=True).to(DEVICE).eval()
files=[f+'.csv' for f in files]+['manifest.json','decision.json']; path=OUT/'stage6c3d_results.zip'
```
