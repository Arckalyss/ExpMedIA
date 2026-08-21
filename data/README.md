# Data

This folder is intentionally empty in the repository.

The project is built on the **MIMIC-III Clinical Database**, a critical-care
dataset that requires completing PhysioNet's CITI "Data or Specimens Only
Research" training and signing a data use agreement before access is granted:
https://physionet.org/content/mimiciii/

Because of that restriction, neither the raw MIMIC-III tables nor the
processed `diabetes_clinical_notes.csv` dataset are included here. To
reproduce the pipeline:

1. Obtain credentialed access to MIMIC-III and download `NOTEEVENTS.csv` and
   `DIAGNOSES_ICD.csv` into `data/raw_mimic/`.
2. Run [`src/build_dataset.py`](../src/build_dataset.py) to produce
   `data/processed/diabetes_clinical_notes.csv`.
3. Upload that CSV to your own Google Drive and point the notebooks in
   [`notebooks/`](../notebooks/) at it — see the main [README](../README.md)
   for details.

If you don't have MIMIC-III access, you can still read through the notebooks
end-to-end (they keep their original outputs/plots from the author's runs),
or point the pipeline at any other binary-labeled clinical-text dataset with
a `TEXT` and `label` column.
