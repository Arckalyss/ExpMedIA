# ExpMedIA : Explainability of BERT-based Models in Clinical NLP

A systematic evaluation of three post-hoc explainability methods, **Integrated Gradients**, **SHAP**, and **LIME**, applied to four fine-tuned BERT variants performing diabetes detection on MIMIC-III clinical notes.

📄 Full write-up: [`report/ExpMedIA_Rapport_Roman_Dard.pdf`](report/ExpMedIA_Rapport_Roman_Dard.pdf)
👤 Author: Roman Dard, ENSTA IP Paris, CSN, under the supervision of Dr. Frédéric Le Roy and Dr. Raul Mazo Pena

## Overview

BERT-based models can achieve high performance on clinical NLP tasks, however their internal decision-making can largely be considered as baing black-boxes, a problem that limits its deployement in medical settings. This project asks: **how explainable are state-of-the-art BERT-based models when applied to clinical text in realistic settings?**

The pipeline:
1. Fine-tunes **BERT-base**, **BioBERT**, **Bio_ClinicalBERT**, and **DistilBERT** as binary classifiers (diabetic / non-diabetic) using the MIMIC-III dataset, it uses a 3-fold cross-validation to do so.
2. Applies explainability methods, **Integrated Gradients**, **SHAP**, and **LIME** to each model. And measure **faithfulness** using deletion, insertion, AUC and sensitivity.
3. Calculates **cross-model** and **cross-method agreement** thanks to Jaccard similarity and Spearman correlation through top-K important words.
4. Runs a **qualitative case study**. It permits to show that a confidence of 96.2% can still fail to handle the negation perfectly highlighting the limits of the model's confidence. It also shed light on the limits of explainability methods.

<p align="center">
  <img src="assets/negation_case_study.png" alt="Signed word attributions from IG, SHAP, and LIME on a note containing &quot;no insulin required&quot; only LIME assigns a negative score to the word &quot;no&quot;" width="900">
</p>

> Bio_ClinicalBERT predicts *Diabetic* with high confidence (around 96%) even though the note states *"no insulin required"*. IG (left) and SHAP (middle) both attribute a high value to *insulin* missing the negation. LIME (right) is the only method to catch *"no"* and *"modification"* being therefore the only method to partially point out what the model missed.

## Key Results

| Model | Macro F1 | ROC-AUC |
|---|---|---|
| BERT-base | 0.785 ± 0.005 | 0.881 ± 0.004 |
| Bio_ClinicalBERT | 0.781 ± 0.005 | 0.874 ± 0.003 |
| BioBERT | 0.781 ± 0.003 | 0.873 ± 0.002 |
| DistilBERT | 0.783 ± 0.004 | 0.877 ± 0.002 |

All four models tend to similar performances, domain-specific models such as BioBERT and Bio_ClinicalBERT don't excel in comparison to the other models. Likely because task-specific fine-tuning helped to compensate for pretraining-corpuses. The classification task asked is also likely to be solvable via lexical patterns identifiying keywords such as *diabetes* or *insulin*. The simplicity of the resolution may explain the fact that the medical models don't use their edge as much as we could expect.

| XAI method | Deletion AUC (↓ better) | Top-10 clinical relevance |
|---|---|---|
| Integrated Gradients | ~0.52 (most faithful) | 55% |
| SHAP | 0.54–0.64 | 33% |
| LIME | 0.59–0.66 | **80%** (most clinically relevant) |

Cross-method agreement is consistently low, shedding light on the fact that the three methods are **complementary**:

<p align="center">
  <img src="assets/cross_method_jaccard_clinicalbert.png" alt="3x3 heatmap of Jaccard similarity between IG, SHAP, and LIME top-20 word lists for Bio_ClinicalBERT" width="480">
</p>

> Cross-method Jaccard similarity for Bio_ClinicalBERT (top-20 word lists, averaged over 3 runs — see [`03_cross_model_cross_method_analysis.ipynb`](notebooks/03_cross_model_cross_method_analysis.ipynb)). IG and LIME overlap the most (0.29), SHAP and LIME the least (0.21), such low results obtained confirms that each method captures a different piece of the motivations of the decision given by the model. 

See the [report](report/ExpMedIA_Rapport_Roman_Dard.pdf) for full methodology, all result tables, and the discussion.

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── LICENSE
├── assets/                                  # result images embedded in this README
├── report/
│   └── ExpMedIA_Rapport_Roman_Dard.pdf      # full scientific report
├── data/
│   └── README.md                            # MIMIC-III access instructions (no data committed)
├── src/
│   ├── build_dataset.py                     # raw MIMIC-III tables -> labeled, balanced CSV
│   └── check_environment.py                 # smoke test: transformers + Hub connectivity
└── notebooks/                               # run in this order, on Google Colab
    ├── 01_finetuning_bert_variants.ipynb            # stage 1 — fine-tune the 4 models
    ├── 02_xai_explainability_pipeline.ipynb          # stage 2 — IG / SHAP / LIME + faithfulness
    ├── 03_cross_model_cross_method_analysis.ipynb    # stage 3 — aggregate & compare
    └── 04_case_study_visualization.ipynb             # standalone — the negation case study
```



## Reproducing the Pipeline

> **This code cannot be run as-is.** MIMIC-III is a credentialed-access dataset (PhysioNet), and the fine-tuned model (~4 models × 3 folds) are too large to be deposited on GitHub. The original run used a Google Drive and google colab to train and access to the models. To reproduce the pipeline, mount **your** Drive and link it at **your** MIMIC-III dataset or an equivalent.

1. **Get MIMIC-III access.** Complete PhysioNet's credentialing process for [MIMIC-III](https://physionet.org/content/mimiciii/) and download `NOTEEVENTS.csv` + `DIAGNOSES_ICD.csv`.
2. **Build the dataset.**
   ```bash
   pip install -r requirements.txt
   python src/build_dataset.py
   ```
   This produces `data/processed/diabetes_clinical_notes.csv` which contains 24k discharge summaries, balanced 50/50 between diabetic and non-diabetic, labeled from ICD-9 code 250.x.
3. **Upload the CSV to your Google Drive**, then open [`notebooks/01_finetuning_bert_variants.ipynb`](notebooks/01_finetuning_bert_variants.ipynb), update the paths to match your Drive layout, run it using GPU otherwise the pipeline takes too long to run. Running will still take multiple hours.
4. Run `02` → `03` → `04` in order, update `BASE_MODELS_PATH` / `BASE_RESULTS_PATH` / `DATA_PATH` to yur configuration.

If you don't have MIMIC-III access, the notebooks are still readable due to the fact that they retain outputs obtained in consequence it is possible to read the pipeline without executing. 

## Methodology Summary

- **Models:** BERT-base, BioBERT, Bio_ClinicalBERT, DistilBERT (encoder-only, 256-token max length, `AdamW`, lr 2e-5, 3 epochs, 3-fold stratified CV).
- **Explainability methods:**
  - *Integrated Gradients* : gradient integral along a path (zero-embedding baseline).
  - *SHAP* : Shapley values via `shap.maskers.Text`, 200 model calls limit.
  - *LIME* : local linear, word-removal perturbations.
- **Faithfulness metrics:** deletion AUC and insertion AUC (masking and revealing tokens).
- **Agreement metrics:** Jaccard similarity and Spearman correlation on top-20 word lists. Cmputed accross explainability methods but also accross models.

## Limitations

(Full discussion in report §VII.) Notes are truncated to 256 tokens. SHAP's `[MASK]` token used for perturbations is not nautral since it was used for training. Top-20 word-list intersections can be small limiting agreement scores. LIME consider word level perturbations while IG and SHAP are on token level explanations making it difficult to compare in the deletion test. 

## Citation

If you reference this work, please cite the report:

```
R. Dard, "ExpMedIA: Explainability of BERT-based Models in Clinical NLP,"
ENSTA IP Paris, 2026.
```

## License

Code in this repository is released under the [MIT License](LICENSE). This does **not** extend to MIMIC-III itself, which remains subject to PhysioNet's data use agreement.
