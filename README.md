# MRI classification of intracranial germ cell tumors

[中文使用指南](docs/usage.zh-CN.md) · [论文方法与代码对照](docs/methods-audit.zh-CN.md)

Research code for two patient-level MRI classification tasks. The primary task identifies germ cell tumors (GCTs) among midline intracranial lesions. The secondary task identifies nongerminomatous germ cell tumors (NGGCTs) among pathology-confirmed GCTs. Mixed GCTs belong to the NGGCT group. The four MRI inputs are T1WI, contrast-enhanced T1WI, T2WI and FLAIR.

The workflow compares a clinical model (CL) with radiomics (RA), voxel-vote deep learning (DL) and clinical–imaging fusion (FU). Each imaging branch can use a reviewed manual mask (M) or an automatic mask (A). The study directory contains code only. Patient images, clinical records and fitted study weights are not distributed.

## Repository guide

| Directory | Contents |
| --- | --- |
| [data](gct_pipeline/data) | Patient manifest, cohort and endpoint definitions, N4 correction, registration, brain extraction and cropping |
| [radiomics](gct_pipeline/radiomics) | PyRadiomics extraction, scanner-model ComBat, repeated feature selection and paired mask ICC |
| [segmentation](gct_pipeline/segmentation) | nnU-Net and MedNeXt training, out-of-fold masks, hard voxel labels and patient votes |
| [modeling](gct_pipeline/modeling) | Clinical and radiomic design matrices, classifier grids, training, fusion and frozen inference |
| [evaluation](gct_pipeline/evaluation) | Patient-level discrimination, calibration, decision curves, paired model contrasts and segmentation Dice |
| [workflows](gct_pipeline/workflows) | Both tasks and all seven model branches |
| [protocols](protocols) · [environment](environment) · [upstream](upstream) | Named run settings, Python dependencies and pinned upstream source repositories |

## Installation and inputs

Run the commands from the repository root in a dedicated Python environment. The raw-image path uses the ANTs commands `N4BiasFieldCorrection` and `antsRegistrationSyNQuick.sh` and FSL `bet` on the system path. Neural network training uses PyTorch with CUDA. Starting from prepared, co-registered NIfTI images skips the external preprocessing tools.

```bash
git clone --recurse-submodules https://github.com/DrWHJ/Germ-Cell-Tumor-Diagnostic-Model.git
cd Germ-Cell-Tumor-Diagnostic-Model
python install.py
python -m gct_pipeline.data.manifest cases.csv
```

Fill the generated CSV with one row per patient. Relative image paths are resolved against the CSV directory.

| Fields | Expected values |
| --- | --- |
| `id`, `cohort` | Unique pseudonymous ID. Use `development`, `internal`, `external` or `temporal` for the previously assigned cohort. |
| `diagnosis` | `other`, `germinoma`, `nggct` or `mixed`. Required for development and evaluation. |
| `T1`, `T1C`, `T2`, `FLAIR`, `manual` | NIfTI paths. The reference tumor mask is binary and shares the CE-T1WI geometry. Development segmentation and the manual branches require reference masks. |
| `scanner`, `age`, `sex`, `location` | Scanner **model**, age in years, sex (female 1, male 0) and tumor site. ComBat retains age and sex. A scanner absent from its fitted training data causes an error. |
| `afp`, `afp_uln`, `hcg`, `hcg_uln` | Measured AFP and β-hCG with their assay-specific upper reference limits in matching units. Leave unmeasured marker values blank. |

## Run the study

The [32-bin profile](protocols/radiomics_32bins.args) passes `--bins 32` to the extractor, which sets PyRadiomics `binCount=32`. For features that use discretization, the bins span the intensities of the original or filtered image within the tumor ROI.

```bash
python -m gct_pipeline.data.preprocess cases.csv work/prepared
python -m gct_pipeline.radiomics.features work/prepared/cases.csv manual work/manual.csv --scale 1 "@protocols/radiomics_32bins.args"
python -m gct_pipeline.modeling.study work/prepared/cases.csv work/manual_ra --task primary --branch RA --source manual --features work/manual.csv --feature-selection-scope development
```

To run both tasks with all seven branches directly from the prepared images, use a fresh output directory. This trains multiple segmentation and classification networks and performs repeated grid searches.

```bash
python -m gct_pipeline.workflows.suite work/prepared/cases.csv work/study --scale 1 "@protocols/radiomics_32bins.args"
```

The profile applies to features extracted during the run. A CSV supplied with `--features` bypasses extraction and retains its original discretization.

### Radiomic feature selection

The default, `--feature-selection-scope development`, follows the original two-stage design. For each radiomics or fusion configuration, supervised screening produces one list of radiomic features from the entire development cohort, before downstream ComBat harmonization. The five-fold classifier comparison reuses the selected column names and fits ComBat on each classifier training split. The outcomes of patients held out from classifier fitting have therefore contributed to feature selection. Development cross-validation performance may be optimistic. The internal holdout, external and temporal evaluation cohorts are excluded from feature selection and classifier fitting.

The original selector ranked features by how often they were selected across repeated development splits. With five repeats of five splits, a frequency of 80% means selection in at least 20 of 25 fits. If none reached the cutoff, the selector retained up to ten of the most frequently selected features that appeared at least once. Frequency measures repeatability within the sampled development population. Performance on the held-out cohorts and consistency of feature selection across hospitals are separate questions.

For a sensitivity analysis, use `--feature-selection-scope fold` in the study or suite command. This repeats supervised selection within each training split, including the splits used to tune the classifier. Each held-out patient receives a prediction from the model trained on the corresponding selected columns. Start with the full candidate feature matrix for the chosen task, sequences and mask source. Supplying a table already narrowed by outcome-based screening on all development patients carries that earlier selection into every fold.

```bash
python -m gct_pipeline.modeling.study work/prepared/cases.csv work/manual_ra_fold --task primary --branch RA --source manual --features work/manual.csv --feature-selection-scope fold
```

To test the profile without patient data, run `python -m unittest discover -s tests -v`. The tests exercise extraction on four synthetic images and check the arguments dispatched by the two-task workflow.

## From voxel labels to a patient decision

The automatic workflow first predicts a tumor mask. A diagnostic network produces hard labels for background (0), the negative tumor class (1) and the positive tumor class (2). Within the selected region, the continuous patient score is `n₂ / (n₁ + n₂)`. The fusion model receives a binary vote at 0.50. A tie gives a positive vote. An empty denominator gives a missing score. The numeric labels and edge-case rules are explicit implementation choices.

To count votes from existing NIfTI predictions, place one file per patient in each directory, using matching filenames.

```bash
python -m gct_pipeline.segmentation.vote class_maps votes.csv --roi tumor_masks
```

## Outputs and interpretation

Each study run writes `config.json`, `predictions.csv`, `metrics.csv`, `calibration.csv`, `curves.csv`, `dca.csv` and `coverage.csv`. Trained tabular branches also write `model.joblib`, fold records and hyperparameter grids. For inference, retain the trained run directory and the network cache referenced by `frozen.json`.

For RA and FU runs with development-wide screening, the run directory also contains `development_features.json` (the selected columns), `feature_selection_frequency.csv` (selection frequency) and `feature_selection_fold_records.csv` (the screening fits). These files document the selection performed in that run.

```bash
python -m gct_pipeline.modeling.infer work/study/primary/A-FU new_prepared_cases.csv work/new_predictions
```

For MRI-only automatic localization, omit the manual-mask column from the new-case manifest. The A-FU classifier also requires the clinical predictors and scanner model.

The feature-selection scope applies to the radiomic columns in RA and FU. CL and DL do not run the radiomic selector. In the current DL implementation, manual masks supervise voxel classes in both branches, and mask source determines the region used for voting. Historical feature lists, fitted study weights and settings are needed for a patient-level comparison with the published predictions. The [methods audit](docs/methods-audit.zh-CN.md) describes the correspondence with the study.

## Upstream implementations

[nnU-Net](https://github.com/MIC-DKFZ/nnUNet/tree/834b80ffa8517e6cd2981982eb7edc75b2d131d8) and [MedNeXt](https://github.com/MIC-DKFZ/MedNeXt/tree/0b78ed869fbd1cc2fd38754d2f8519f1b72d43ba) are included as Git submodules. Their source code, license notices and citation instructions remain in their respective directories.
