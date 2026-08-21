"""Build the balanced diabetes-detection dataset from a raw MIMIC-III export.

Reads NOTEEVENTS.csv and DIAGNOSES_ICD.csv from a local, credentialed MIMIC-III
export, extracts discharge summaries, labels each note as diabetic (1) or
non-diabetic (0) based on ICD-9 code 250.x, and writes a balanced 50/50 sample
to data/processed/diabetes_clinical_notes.csv.

This script must be run locally against your own MIMIC-III export before the
Colab notebooks in notebooks/ can be used — see the project README for access
requirements (PhysioNet credentialing) and setup instructions.

Usage:
    python src/build_dataset.py
"""

from pathlib import Path

import pandas as pd

# ── Paths — adjust to your local MIMIC-III export location ─────────────────
DATA_DIR = Path("data/raw_mimic")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NOTEEVENTS_PATH = DATA_DIR / "NOTEEVENTS.csv"
DIAGNOSES_PATH = DATA_DIR / "DIAGNOSES_ICD.csv"

OUTPUT_FILE = OUTPUT_DIR / "diabetes_clinical_notes.csv"

# Minimum word count for a note to be kept, and the number of positive /
# negative samples drawn for the final balanced dataset.
MIN_WORD_COUNT = 100
N_SAMPLES_PER_CLASS = 14000


def load_data():
    """Load the raw NOTEEVENTS and DIAGNOSES_ICD tables."""
    print("Loading NOTEEVENTS...")
    notes = pd.read_csv(NOTEEVENTS_PATH)

    print("Loading DIAGNOSES_ICD...")
    diagnoses = pd.read_csv(DIAGNOSES_PATH)

    return notes, diagnoses


def filter_discharge_summaries(notes):
    """Keep only discharge summaries, dropping rows with missing text."""
    print("Filtering discharge summaries...")
    notes = notes[notes["CATEGORY"] == "Discharge summary"]
    notes = notes[["HADM_ID", "TEXT"]]
    notes = notes.dropna()
    return notes


def get_diabetes_hadm_ids(diagnoses):
    """Return the set of admission IDs with an ICD-9 diabetes diagnosis (250.x)."""
    print("Identifying diabetes admissions...")

    diagnoses["ICD9_CODE"] = diagnoses["ICD9_CODE"].astype(str)
    diabetes = diagnoses[diagnoses["ICD9_CODE"].str.startswith("250")]
    diabetes_hadm = set(diabetes["HADM_ID"].unique())

    print(f"Found {len(diabetes_hadm)} admissions with diabetes")
    return diabetes_hadm


def create_labeled_dataset(notes, diabetes_hadm):
    """Attach a binary diabetes label to each note based on its admission ID."""
    print("Creating labels...")

    notes["label"] = notes["HADM_ID"].apply(
        lambda x: 1 if x in diabetes_hadm else 0
    )

    return notes


def basic_cleaning(df):
    """Normalize whitespace and drop notes that are too short to be informative."""
    print("Cleaning text...")

    df["TEXT"] = df["TEXT"].str.replace("\n", " ", regex=False)
    df["TEXT"] = df["TEXT"].str.replace("\r", " ", regex=False)

    df["word_count"] = df["TEXT"].apply(lambda x: len(x.split()))
    df = df[df["word_count"] > MIN_WORD_COUNT]
    df = df.drop(columns=["word_count"])

    return df


def balance_dataset(df, n_samples=N_SAMPLES_PER_CLASS):
    """Downsample to an equal number of positive and negative notes, then shuffle."""
    print("Balancing dataset...")

    positives = df[df["label"] == 1].sample(n=n_samples, random_state=42)
    negatives = df[df["label"] == 0].sample(n=n_samples, random_state=42)

    balanced = pd.concat([positives, negatives])
    balanced = balanced.sample(frac=1, random_state=42)

    return balanced


def main():
    notes, diagnoses = load_data()

    notes = filter_discharge_summaries(notes)
    diabetes_hadm = get_diabetes_hadm_ids(diagnoses)

    df = create_labeled_dataset(notes, diabetes_hadm)
    df = basic_cleaning(df)
    df = balance_dataset(df)

    print("Saving dataset...")
    df.to_csv(OUTPUT_FILE, index=False)

    print("Done.")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
