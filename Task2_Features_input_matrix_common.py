from __future__ import annotations

import copy
import json
import os
import random
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import Tensor, nn
from torch.nn import functional as F

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR

INPUT_SCENARIO = 1

FIXED_CLASSIFICATION_SPLIT_SEED = 55

FIXED_REGRESSION_SPLIT_SEEDS: Dict[str, int] = {
    "Environmental Fate Indexes": 175,
    "Aquatic Hazard Indexes": 243,
    "Health Endpoint Indexes (HEIs)": 166,
    "Blood-Brain Barrier (D Indexes)": 58,
    "CYP 3A4 Inhibitor (M Indexes)": 181,
    "NR pathway-related indicators": 990,
    "SR pathway-related indicators": 223,
}

PRINT_TRAINING_LOSS_EVERY_N_EPOCHS = 10

SAVE_DETAILED_ARTIFACTS = False

SAVE_SHAP_RESULTS = True
SHAP_BACKGROUND_MAX_SAMPLES = 100
SHAP_RETURN_COMPATIBILITY_NOTE = "Supports input-major and output-major GradientExplainer outputs"

SHAP_GRADIENT_NSAMPLES = 200
SHAP_PROGRESS_EVERY_N_SAMPLES = 10
SHAP_MAX_DISPLAY = 20
SHAP_SAVE_BAR_PLOT = True
SHAP_SAVE_BEESWARM_PLOT = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

USE_ALL_RAW_SAMPLES_FOR_UNSUPERVISED_PRETRAINING = True
PRETRAINING_RANDOM_SEED = 2026

AE_HIDDEN_DIM = 128
EMBEDDING_DIM = 32
AE_EPOCHS = 400
GCN_EPOCHS = 400
PRETRAIN_BATCH_SIZE = 16
PRETRAIN_LR = 1e-3
PRETRAIN_PATIENCE = 60
DROPOUT = 0.01

REALFORMER_D_MODEL = 64
REALFORMER_HEADS = 4
REALFORMER_LAYERS = 2
CLASSIFICATION_EPOCHS = 800
CLASSIFICATION_BATCH_SIZE = 16
CLASSIFICATION_LR = 1e-3
CLASSIFICATION_PATIENCE = 120
CLASSIFICATION_WEIGHT_DECAY = 1e-4

RESNET_HIDDEN_DIM = 128
RESNET_NUM_BLOCKS = 3
REGRESSION_EPOCHS = 800
REGRESSION_BATCH_SIZE = 16
REGRESSION_LR = 1e-3
REGRESSION_PATIENCE = 120
REGRESSION_WEIGHT_DECAY = 1e-4
HUBER_BETA = 1.0

BOB_FILE = "BoB_Data.csv"
RDKIT_FILE = "RDKit_Data.csv"
GRAPH_FILE = "Molecular_Graph_Data.xlsx"
DEPENDENT_FILE = "Dependent_Variable.xlsx"
REALFORMER_DIR = PROJECT_DIR / "realformer"
if not REALFORMER_DIR.exists() and (PROJECT_DIR.parent / "realformer").exists():
    REALFORMER_DIR = PROJECT_DIR.parent / "realformer"

if not (DATA_DIR / BOB_FILE).exists() and (PROJECT_DIR.parent / BOB_FILE).exists():
    DATA_DIR = PROJECT_DIR.parent

OUTPUT_DIR = PROJECT_DIR / (
    f"outputs_scenario_{INPUT_SCENARIO}_fixed_task_seeds_with_original_feature_shap"
)
TEST_METRICS_TXT = OUTPUT_DIR / (
    f"test_metrics_scenario_{INPUT_SCENARIO}_fixed_task_seeds.txt"
)
SHAP_OUTPUT_DIR = OUTPUT_DIR / "shap_results"
TASK_ARTIFACT_DIR = OUTPUT_DIR / "task_artifacts"
SHARED_FEATURE_BUNDLE_PATH = TASK_ARTIFACT_DIR / f"shared_features_scenario_{INPUT_SCENARIO}.joblib"
CLASSIFICATION_ARTIFACT_PATH = TASK_ARTIFACT_DIR / f"classification_scenario_{INPUT_SCENARIO}.pt"
REGRESSION_ARTIFACT_DIR = TASK_ARTIFACT_DIR / "regression_models"
REGRESSION_MANIFEST_PATH = TASK_ARTIFACT_DIR / f"regression_manifest_scenario_{INPUT_SCENARIO}.json"


def set_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")


def require_columns(df: pd.DataFrame, columns: Sequence[str], table_name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}\nAvailable columns: {list(df.columns)}")


def find_column_case_insensitive(columns: Iterable[str], target: str) -> str:
    lookup = {str(c).strip().lower(): c for c in columns}
    key = target.strip().lower()
    if key not in lookup:
        raise ValueError(f"Required column '{target}' was not found. Available columns: {list(columns)}")
    return lookup[key]


def clean_numeric_frame(df: pd.DataFrame, feature_cols: Sequence[str], table_name: str) -> pd.DataFrame:
    numeric = df.loc[:, feature_cols].apply(pd.to_numeric, errors="coerce")
    all_nan = numeric.columns[numeric.isna().all(axis=0)].tolist()
    if all_nan:
        raise ValueError(
            f"The following candidate predictor columns in {table_name} cannot be parsed as numeric values or are entirely empty: {all_nan}"
        )
    return numeric


def save_json(data: dict, path: Path) -> None:
    def converter(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Cannot serialize {type(obj)}")

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=converter)


def parse_scenario(scenario: int) -> Tuple[bool, bool, bool, str]:
    mapping = {
        1: (True, True, True, "Graph + RDKit + BoB"),
        2: (True, True, False, "Graph + RDKit"),
        3: (True, False, False, "Graph only"),
    }
    if scenario not in mapping:
        raise ValueError("INPUT_SCENARIO must be 1, 2, or 3.")
    return mapping[scenario]


def import_realformer_encoder(realformer_dir: Path):
    parent = realformer_dir.parent
    if realformer_dir.exists() and (realformer_dir / "core.py").exists():
        if str(parent) not in sys.path:
            sys.path.insert(0, str(parent))
        from realformer.core import RealFormerEncoder

        return RealFormerEncoder

    fallback_core = parent / "core.py"
    if fallback_core.exists():
        if str(parent) not in sys.path:
            sys.path.insert(0, str(parent))
        from core import RealFormerEncoder

        return RealFormerEncoder

    raise FileNotFoundError(
        "RealFormer code was not found. Ensure that realformer/core.py (and __init__.py) is located in the script directory or its parent project directory."
    )


def load_input_tables(project_dir: Path) -> dict:
    bob_path = project_dir / BOB_FILE
    rdkit_path = project_dir / RDKIT_FILE
    graph_path = project_dir / GRAPH_FILE
    dependent_path = project_dir / DEPENDENT_FILE
    for path in (bob_path, rdkit_path, graph_path, dependent_path):
        ensure_file(path)

    bob = pd.read_csv(bob_path, encoding="utf-8-sig")
    rdkit = pd.read_csv(rdkit_path, encoding="utf-8-sig")

    graph_xls = pd.ExcelFile(graph_path)
    if len(graph_xls.sheet_names) < 3:
        raise ValueError("Molecular_Graph_Data.xlsx must contain at least three worksheets.")
    graph_summary = pd.read_excel(graph_path, sheet_name=graph_xls.sheet_names[0])
    atom_features = pd.read_excel(graph_path, sheet_name=graph_xls.sheet_names[1])
    edge_features = pd.read_excel(graph_path, sheet_name=graph_xls.sheet_names[2])

    dep_xls = pd.ExcelFile(dependent_path)
    if len(dep_xls.sheet_names) < 2:
        raise ValueError("Dependent_Variable.xlsx must contain at least two worksheets: classification and regression.")
    classification = pd.read_excel(dependent_path, sheet_name=dep_xls.sheet_names[0])
    regression = pd.read_excel(dependent_path, sheet_name=dep_xls.sheet_names[1])

    ordinary_frames = {
        "BoB_Data": bob,
        "RDKit_Data": rdkit,
        "Graph_Summary": graph_summary,
        "Atom_Features": atom_features,
        "Edge_Features": edge_features,
        "Classification": classification,
    }
    for name, frame in ordinary_frames.items():
        smiles_col = find_column_case_insensitive(frame.columns, "SMILES")
        if smiles_col != "SMILES":
            frame.rename(columns={smiles_col: "SMILES"}, inplace=True)
        frame["SMILES"] = frame["SMILES"].astype(str).str.strip()
        if frame["SMILES"].eq("").any():
            raise ValueError(f"{name} contains empty SMILES values.")

    try:
        regression_smiles_col = find_column_case_insensitive(regression.columns, "SMILES")
    except ValueError:
        reference_smiles = set(classification["SMILES"].astype(str).str.strip())
        overlaps = {
            col: len(set(regression[col].astype(str).str.strip()) & reference_smiles)
            for col in regression.columns
        }
        regression_smiles_col, best_overlap = max(overlaps.items(), key=lambda kv: kv[1])
        if best_overlap == 0:
            raise ValueError(
                "The regression worksheet has no column named SMILES, and no matching column could be inferred from the SMILES values in the classification worksheet."
            )
    if regression_smiles_col != "SMILES":
        regression.rename(columns={regression_smiles_col: "SMILES"}, inplace=True)
    regression["SMILES"] = regression["SMILES"].astype(str).str.strip()
    if regression["SMILES"].eq("").any():
        raise ValueError("Regression contains empty SMILES values.")

    for name, frame in ordinary_frames.items():
        abbr_col = find_column_case_insensitive(frame.columns, "Abberivations")
        if abbr_col != "Abberivations":
            frame.rename(columns={abbr_col: "Abberivations"}, inplace=True)
        frame["Abberivations"] = frame["Abberivations"].astype(str).str.strip()

    try:
        regression_abbr_col = find_column_case_insensitive(regression.columns, "Abberivations")
    except ValueError:
        reference_abbr = set(classification["Abberivations"].astype(str).str.strip())
        abbr_overlaps = {
            col: len(set(regression[col].astype(str).str.strip()) & reference_abbr)
            for col in regression.columns
            if col != "SMILES"
        }
        regression_abbr_col, best_abbr_overlap = max(abbr_overlaps.items(), key=lambda kv: kv[1])
        if best_abbr_overlap == 0:
            raise ValueError(
                "The regression worksheet has no column named Abberivations, and no matching column could be inferred from the classification worksheet."
            )
    if regression_abbr_col != "Abberivations":
        regression.rename(columns={regression_abbr_col: "Abberivations"}, inplace=True)
    regression["Abberivations"] = regression["Abberivations"].astype(str).str.strip()

    all_keyed_frames = {
        **ordinary_frames,
        "Regression": regression,
    }
    for name, frame in all_keyed_frames.items():
        if frame["Abberivations"].eq("").any():
            raise ValueError(f"{name} contains empty Abberivations values, so molecular records cannot remain unique when SMILES values are duplicated.")
        frame["Sample_ID"] = frame["SMILES"] + "__" + frame["Abberivations"]
        if name not in {"Atom_Features", "Edge_Features"} and frame["Sample_ID"].duplicated().any():
            example = frame.loc[frame["Sample_ID"].duplicated(keep=False), "Sample_ID"].head(5).tolist()
            raise ValueError(f"The SMILES + Abberivations combinations in {name} are still not unique. Examples: {example}")

    def feature_cols_after_smiles(frame: pd.DataFrame, table_name: str) -> List[str]:
        start = list(frame.columns).index("SMILES") + 1
        cols = [c for c in frame.columns[start:] if c != "Sample_ID"]
        if not cols:
            raise ValueError(f"No predictor columns were found after SMILES in {table_name}.")
        return cols

    bob_cols = feature_cols_after_smiles(bob, "BoB_Data")
    rdkit_cols = feature_cols_after_smiles(rdkit, "RDKit_Data")

    num_atoms_col = find_column_case_insensitive(graph_summary.columns, "Num_Atoms")
    graph_start = list(graph_summary.columns).index(num_atoms_col)
    graph_summary_cols = [c for c in graph_summary.columns[graph_start:] if c != "Sample_ID"]

    atom_symbol_col = find_column_case_insensitive(atom_features.columns, "Atom_Symbol")
    atom_start = list(atom_features.columns).index(atom_symbol_col) + 1
    atom_cols = [c for c in atom_features.columns[atom_start:] if c != "Sample_ID"]

    target_symbol_col = find_column_case_insensitive(edge_features.columns, "Target_Atom_Symbol")
    edge_start = list(edge_features.columns).index(target_symbol_col) + 1
    edge_cols = [c for c in edge_features.columns[edge_start:] if c != "Sample_ID"]

    require_columns(atom_features, ["SMILES", "Atom_Index"], "Atom_Features")
    require_columns(
        edge_features,
        ["SMILES", "Source_Atom_Index", "Target_Atom_Index"],
        "Edge_Features",
    )

    class_label_col = find_column_case_insensitive(
        classification.columns, "Risk Subtype Classification Labels"
    )
    fate_start_col = find_column_case_insensitive(regression.columns, "Environmental Fate Indexes")
    reg_start = list(regression.columns).index(fate_start_col)
    regression_cols = [c for c in regression.columns[reg_start:] if c != "Sample_ID"]

    bob_numeric = clean_numeric_frame(bob, bob_cols, "BoB_Data")
    rdkit_numeric = clean_numeric_frame(rdkit, rdkit_cols, "RDKit_Data")
    graph_summary_numeric = clean_numeric_frame(graph_summary, graph_summary_cols, "Graph_Summary")
    atom_numeric = clean_numeric_frame(atom_features, atom_cols, "Atom_Features")
    edge_numeric = clean_numeric_frame(edge_features, edge_cols, "Edge_Features")
    regression_numeric = clean_numeric_frame(regression, regression_cols, "Regression")

    bob.loc[:, bob_cols] = bob_numeric
    rdkit.loc[:, rdkit_cols] = rdkit_numeric
    graph_summary.loc[:, graph_summary_cols] = graph_summary_numeric
    atom_features.loc[:, atom_cols] = atom_numeric
    edge_features.loc[:, edge_cols] = edge_numeric
    regression.loc[:, regression_cols] = regression_numeric

    return {
        "bob": bob,
        "rdkit": rdkit,
        "graph_summary": graph_summary,
        "atom_features": atom_features,
        "edge_features": edge_features,
        "classification": classification,
        "regression": regression,
        "bob_cols": bob_cols,
        "rdkit_cols": rdkit_cols,
        "graph_summary_cols": graph_summary_cols,
        "atom_cols": atom_cols,
        "edge_cols": edge_cols,
        "class_label_col": class_label_col,
        "regression_cols": regression_cols,
    }


def validate_and_align_smiles(tables: dict) -> Tuple[List[str], pd.DataFrame]:
    frames_unique = {
        "BoB_Data": tables["bob"],
        "RDKit_Data": tables["rdkit"],
        "Graph_Summary": tables["graph_summary"],
        "Classification": tables["classification"],
        "Regression": tables["regression"],
    }
    for name, frame in frames_unique.items():
        dup = frame["Sample_ID"].duplicated(keep=False)
        if dup.any():
            example = frame.loc[dup, "Sample_ID"].head(5).tolist()
            raise ValueError(f"{name} contains duplicate internal Sample_ID values. Examples: {example}")

    sets = [set(frame["Sample_ID"]) for frame in frames_unique.values()]
    common = set.intersection(*sets)
    if len(common) < 10:
        raise ValueError(f"Only {len(common)} molecular records are shared across all input tables, which is insufficient for a reliable train/validation/test split.")

    ordered_sample_ids = [
        sid for sid in tables["classification"]["Sample_ID"].tolist() if sid in common
    ]
    class_df = tables["classification"].set_index("Sample_ID").loc[ordered_sample_ids]
    reg_df = tables["regression"].set_index("Sample_ID").loc[ordered_sample_ids]
    label_col = tables["class_label_col"]

    labels_raw = pd.to_numeric(class_df[label_col], errors="coerce")
    if labels_raw.isna().any():
        missing = labels_raw[labels_raw.isna()].index.tolist()[:5]
        raise ValueError(f"Classification labels contain missing or non-numeric values. Example Sample_ID values: {missing}")
    labels_raw = labels_raw.astype(int)
    unique_labels = sorted(labels_raw.unique().tolist())
    if not set(unique_labels).issubset({1, 2, 3, 4, 5}):
        raise ValueError(
            f"Risk Subtype Classification Labels must be integers from 1 to 5. Observed labels: {unique_labels}"
        )

    meta = pd.DataFrame(
        {
            "Sample_ID": ordered_sample_ids,
            "SMILES": class_df["SMILES"].values,
            "Abberivations": class_df["Abberivations"].values,
            "class_label_original_1_to_5": labels_raw.values,
            "class_label_model_0_to_4": labels_raw.values - 1,
        }
    ).set_index("Sample_ID")
    for col in tables["regression_cols"]:
        meta[f"reg__{col}"] = reg_df[col].values

    return ordered_sample_ids, meta


def make_split_indices(y_class: np.ndarray, seed: int) -> Dict[str, np.ndarray]:
    n = len(y_class)
    n_train = int(np.floor(0.8 * n))
    n_val = int(round(0.1 * n))
    n_test = n - n_train - n_val
    if min(n_train, n_val, n_test) < 1:
        raise ValueError("The sample size is insufficient for an 8:1:1 train/validation/test split.")

    all_idx = np.arange(n)
    counts = np.bincount(y_class, minlength=5)
    rare_classes = np.where(counts == 1)[0]
    forced_train_idx = np.where(np.isin(y_class, rare_classes))[0]
    eligible_idx = np.setdiff1d(all_idx, forced_train_idx)
    n_train_eligible = n_train - len(forced_train_idx)
    if n_train_eligible < 1:
        raise ValueError("There are too many singleton classes to retain enough training samples for the 8:1:1 split.")

    rng = np.random.default_rng(seed)
    try:
        outer = StratifiedShuffleSplit(
            n_splits=1, test_size=n_val + n_test, random_state=seed
        )
        train_rel, holdout_rel = next(outer.split(eligible_idx, y_class[eligible_idx]))
        train_idx = np.concatenate([forced_train_idx, eligible_idx[train_rel]])
        holdout_idx = eligible_idx[holdout_rel]
        holdout_labels = y_class[holdout_idx]
        positive_counts = np.bincount(holdout_labels, minlength=5)
        can_stratify_inner = (
            np.all(positive_counts[positive_counts > 0] >= 2)
            and len(np.unique(holdout_labels)) <= n_val
            and len(np.unique(holdout_labels)) <= n_test
        )
        if can_stratify_inner:
            inner = StratifiedShuffleSplit(
                n_splits=1, test_size=n_test, random_state=seed + 1
            )
            val_rel, test_rel = next(inner.split(holdout_idx, holdout_labels))
            val_idx = holdout_idx[val_rel]
            test_idx = holdout_idx[test_rel]
        else:
            holdout_idx = rng.permutation(holdout_idx)
            val_idx = holdout_idx[:n_val]
            test_idx = holdout_idx[n_val:]
    except ValueError:
        eligible_shuffled = rng.permutation(eligible_idx)
        train_idx = np.concatenate([forced_train_idx, eligible_shuffled[:n_train_eligible]])
        holdout_idx = eligible_shuffled[n_train_eligible:]
        val_idx = holdout_idx[:n_val]
        test_idx = holdout_idx[n_val:]

    return {
        "train": np.sort(train_idx),
        "val": np.sort(val_idx),
        "test": np.sort(test_idx),
    }


def make_regression_split_indices(y_target: np.ndarray, seed: int) -> Dict[str, np.ndarray]:
    y_target = np.asarray(y_target, dtype=np.float32).reshape(-1)
    n = len(y_target)
    n_train = int(np.floor(0.8 * n))
    n_val = int(round(0.1 * n))
    n_test = n - n_train - n_val
    capacities = np.array([n_train, n_val, n_test], dtype=int)
    if np.any(capacities < 1):
        raise ValueError("The sample size is insufficient for an 8:1:1 split in the regression task.")

    rng = np.random.default_rng(seed)
    observed_idx = rng.permutation(np.flatnonzero(np.isfinite(y_target)))
    missing_idx = rng.permutation(np.flatnonzero(~np.isfinite(y_target)))
    n_observed = len(observed_idx)
    if n_observed < 3:
        raise ValueError("This regression target has fewer than three valid labels and cannot be divided into training, validation, and test subsets.")

    raw = n_observed * capacities / float(n)
    observed_counts = np.floor(raw).astype(int)
    remainder = int(n_observed - observed_counts.sum())
    fractions = raw - observed_counts
    for split_pos in np.argsort(-fractions):
        if remainder <= 0:
            break
        if observed_counts[split_pos] < capacities[split_pos]:
            observed_counts[split_pos] += 1
            remainder -= 1
    cursor = 0
    while remainder > 0:
        split_pos = cursor % 3
        if observed_counts[split_pos] < capacities[split_pos]:
            observed_counts[split_pos] += 1
            remainder -= 1
        cursor += 1

    minimums = np.array([1, 1, 1], dtype=int)
    if n_observed >= 6:
        minimums = np.array([2, 2, 2], dtype=int)
    for receiver in range(3):
        while observed_counts[receiver] < minimums[receiver]:
            donors = [
                j for j in range(3)
                if observed_counts[j] > minimums[j]
            ]
            if not donors:
                break
            donor = max(donors, key=lambda j: observed_counts[j] - minimums[j])
            observed_counts[donor] -= 1
            observed_counts[receiver] += 1

    groups = []
    offset = 0
    missing_offset = 0
    for observed_count, capacity in zip(observed_counts, capacities):
        current_observed = observed_idx[offset:offset + observed_count]
        offset += observed_count
        n_missing_needed = int(capacity - observed_count)
        current_missing = missing_idx[missing_offset:missing_offset + n_missing_needed]
        missing_offset += n_missing_needed
        group = np.concatenate([current_observed, current_missing])
        groups.append(np.sort(rng.permutation(group)))

    if offset != n_observed or missing_offset != len(missing_idx):
        raise RuntimeError("Sample allocation was incomplete while constructing the regression split.")
    if sum(len(group) for group in groups) != n:
        raise RuntimeError("The total sample count is incorrect after the 8:1:1 regression split.")
    return {"train": groups[0], "val": groups[1], "test": groups[2]}


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(x + self.net(x))


class ResidualMLPAutoencoder(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder_in = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.residual_1 = ResidualBlock(hidden_dim, dropout)
        self.residual_2 = ResidualBlock(hidden_dim, dropout)
        self.to_embedding = nn.Linear(hidden_dim, embedding_dim)

        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: Tensor) -> Tensor:
        h = self.encoder_in(x)
        h = self.residual_1(h)
        h = self.residual_2(h)
        return self.to_embedding(h)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        z = self.encode(x)
        x_rec = self.decoder(z)
        return z, x_rec

@dataclass


class TabularPreprocessor:
    imputer: SimpleImputer
    scaler: StandardScaler

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.scaler.transform(self.imputer.transform(x)).astype(np.float32)


def fit_tabular_preprocessor(x_train: np.ndarray) -> TabularPreprocessor:
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train_imp = imputer.fit_transform(x_train)
    scaler.fit(x_train_imp)
    return TabularPreprocessor(imputer=imputer, scaler=scaler)


def train_tabular_autoencoder(
    x_all: np.ndarray,
    representation_fit_idx: np.ndarray,
    modality_name: str,
    output_dir: Path,
    use_all_raw_samples: bool,
    seed: int,
    save_detailed_artifacts: bool,
    validation_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, ResidualMLPAutoencoder, TabularPreprocessor]:
    preprocessor = fit_tabular_preprocessor(x_all[representation_fit_idx])
    x_scaled = preprocessor.transform(x_all)

    device = torch.device(DEVICE)
    model = ResidualMLPAutoencoder(
        input_dim=x_scaled.shape[1],
        hidden_dim=AE_HIDDEN_DIM,
        embedding_dim=EMBEDDING_DIM,
        dropout=DROPOUT,
    ).to(device)

    x_tensor = torch.as_tensor(x_scaled, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PRETRAIN_LR, weight_decay=1e-5)

    best_loss = float("inf")
    best_state = None
    patience_counter = 0
    rng = np.random.default_rng(seed)
    train_idx = representation_fit_idx.copy()

    val_idx = None if use_all_raw_samples else validation_idx
    if not use_all_raw_samples and (val_idx is None or len(val_idx) == 0):
        raise ValueError("Strict inductive representation learning requires an independent validation subset.")

    history: List[dict] = []
    for epoch in range(1, AE_EPOCHS + 1):
        model.train()
        shuffled = rng.permutation(train_idx)
        batch_losses: List[float] = []
        for start in range(0, len(shuffled), PRETRAIN_BATCH_SIZE):
            batch_idx = torch.as_tensor(shuffled[start : start + PRETRAIN_BATCH_SIZE], device=device)
            xb = x_tensor[batch_idx]
            _, rec = model(xb)
            loss = F.mse_loss(rec, xb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            eval_idx_np = train_idx if use_all_raw_samples else val_idx
            eval_idx = torch.as_tensor(eval_idx_np, device=device)
            _, eval_rec = model(x_tensor[eval_idx])
            eval_loss = float(F.mse_loss(eval_rec, x_tensor[eval_idx]).cpu())

        history.append({
            "epoch": epoch,
            "mean_minibatch_train_mse": float(np.mean(batch_losses)),
            "selection_reconstruction_mse": eval_loss,
            "selection_scope": "all_raw_samples" if use_all_raw_samples else "validation_split",
        })

        if eval_loss < best_loss - 1e-7:
            best_loss = eval_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PRETRAIN_PATIENCE:
                break

    if best_state is None:
        raise RuntimeError(f"The {modality_name} autoencoder failed to train and no valid model was obtained.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        embeddings = model.encode(x_tensor).detach().cpu().numpy().astype(np.float32)

    if save_detailed_artifacts:
        pd.DataFrame(history).to_csv(
            output_dir / f"{modality_name}_unsupervised_pretraining_history.csv",
            index=False,
            encoding="utf-8-sig",
        )
        metric_key = "best_all_raw_reconstruction_mse" if use_all_raw_samples else "best_validation_reconstruction_mse"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "input_dim": x_scaled.shape[1],
                "hidden_dim": AE_HIDDEN_DIM,
                "embedding_dim": EMBEDDING_DIM,
                metric_key: best_loss,
                "use_all_raw_samples_for_unsupervised_pretraining": use_all_raw_samples,
                "representation_fit_n_samples": int(len(representation_fit_idx)),
                "seed": int(seed),
            },
            output_dir / f"{modality_name}_residual_mlp_autoencoder.pt",
        )
        joblib.dump(preprocessor, output_dir / f"{modality_name}_preprocessor.joblib")
    scope = "all-raw-sample" if use_all_raw_samples else "validation"
    if not history or history[-1]["epoch"] % max(1, PRINT_TRAINING_LOSS_EVERY_N_EPOCHS) != 0:
        last = history[-1]
    return embeddings, model, preprocessor

@dataclass


class GraphItem:
    smiles: str
    x: Tensor
    edge_index: Tensor
    edge_attr: Tensor


class EdgeAwareGCNLayer(nn.Module):

    def __init__(self, in_dim: int, out_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim, bias=True)
        self.neighbor_linear = nn.Linear(in_dim, out_dim, bias=False)
        self.edge_linear = nn.Linear(edge_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        n_nodes = x.shape[0]
        if edge_index.numel() == 0:
            return F.gelu(self.norm(self.self_linear(x)))

        src, dst = edge_index[0], edge_index[1]
        messages = self.neighbor_linear(x[src]) + self.edge_linear(edge_attr)
        aggregated = torch.zeros(
            (n_nodes, messages.shape[1]), dtype=x.dtype, device=x.device
        )
        aggregated.index_add_(0, dst, messages)

        degree = torch.zeros((n_nodes, 1), dtype=x.dtype, device=x.device)
        degree.index_add_(0, dst, torch.ones((len(dst), 1), dtype=x.dtype, device=x.device))
        aggregated = aggregated / degree.clamp_min(1.0)
        return F.gelu(self.norm(self.self_linear(x) + aggregated))


class EdgeAwareGCNAutoencoder(nn.Module):

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int, embedding_dim: int) -> None:
        super().__init__()
        self.gcn1 = EdgeAwareGCNLayer(node_dim, hidden_dim, edge_dim)
        self.gcn2 = EdgeAwareGCNLayer(hidden_dim, embedding_dim, edge_dim)
        self.node_decoder = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, node_dim),
        )

    def encode_nodes(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        h = self.gcn1(x, edge_index, edge_attr)
        return self.gcn2(h, edge_index, edge_attr)

    def encode_graph(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tuple[Tensor, Tensor]:
        node_z = self.encode_nodes(x, edge_index, edge_attr)
        graph_z = node_z.mean(dim=0)
        return graph_z, node_z

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tuple[Tensor, Tensor]:
        graph_z, node_z = self.encode_graph(x, edge_index, edge_attr)
        x_rec = self.node_decoder(node_z)
        return graph_z, x_rec


def build_graph_items(
    tables: dict,
    ordered_smiles: Sequence[str],
    representation_fit_idx: np.ndarray,
) -> Tuple[Dict[str, GraphItem], StandardScaler, SimpleImputer, StandardScaler, SimpleImputer]:
    atom_df = tables["atom_features"].copy()
    edge_df = tables["edge_features"].copy()
    atom_cols = tables["atom_cols"]
    edge_cols = tables["edge_cols"]

    reference_smiles = {ordered_smiles[i] for i in representation_fit_idx}
    atom_train = atom_df.loc[atom_df["Sample_ID"].isin(reference_smiles), atom_cols].to_numpy()
    edge_train = edge_df.loc[edge_df["Sample_ID"].isin(reference_smiles), edge_cols].to_numpy()

    atom_imputer = SimpleImputer(strategy="median")
    atom_scaler = StandardScaler()
    atom_scaler.fit(atom_imputer.fit_transform(atom_train))

    edge_imputer = SimpleImputer(strategy="median")
    edge_scaler = StandardScaler()
    edge_scaler.fit(edge_imputer.fit_transform(edge_train))

    atom_processed = atom_imputer.transform(atom_df[atom_cols].to_numpy())
    atom_processed = atom_scaler.transform(atom_processed).astype(np.float32)
    edge_processed = edge_imputer.transform(edge_df[edge_cols].to_numpy())
    edge_processed = edge_scaler.transform(edge_processed).astype(np.float32)

    atom_df[atom_cols] = pd.DataFrame(atom_processed, index=atom_df.index, columns=atom_cols)
    edge_df[edge_cols] = pd.DataFrame(edge_processed, index=edge_df.index, columns=edge_cols)

    graph_items: Dict[str, GraphItem] = {}
    for smiles in ordered_smiles:
        node_rows = atom_df.loc[atom_df["Sample_ID"] == smiles].sort_values("Atom_Index")
        edge_rows = edge_df.loc[edge_df["Sample_ID"] == smiles]
        if node_rows.empty:
            raise ValueError(f"No node features were found for molecular record {smiles}.")

        original_indices = node_rows["Atom_Index"].astype(int).tolist()
        index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(original_indices)}
        node_x = torch.tensor(node_rows[atom_cols].to_numpy(dtype=np.float32), dtype=torch.float32)

        valid_edges = edge_rows.loc[
            edge_rows["Source_Atom_Index"].astype(int).isin(index_map)
            & edge_rows["Target_Atom_Index"].astype(int).isin(index_map)
        ].copy()
        if valid_edges.empty:
            n = len(node_rows)
            src = np.arange(n, dtype=np.int64)
            dst = np.arange(n, dtype=np.int64)
            edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
            edge_attr = torch.zeros((n, len(edge_cols)), dtype=torch.float32)
        else:
            src = valid_edges["Source_Atom_Index"].astype(int).map(index_map).to_numpy(dtype=np.int64)
            dst = valid_edges["Target_Atom_Index"].astype(int).map(index_map).to_numpy(dtype=np.int64)
            edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
            edge_attr = torch.tensor(
                valid_edges[edge_cols].to_numpy(dtype=np.float32), dtype=torch.float32
            )

        graph_items[smiles] = GraphItem(
            smiles=smiles,
            x=node_x,
            edge_index=edge_index,
            edge_attr=edge_attr,
        )

    return graph_items, atom_scaler, atom_imputer, edge_scaler, edge_imputer


def pack_graph_batch(
    graph_items: Dict[str, GraphItem], sample_ids: Sequence[str], device: torch.device
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    x_list: List[Tensor] = []
    edge_index_list: List[Tensor] = []
    edge_attr_list: List[Tensor] = []
    graph_index_list: List[Tensor] = []
    node_offset = 0
    for graph_id, sample_id in enumerate(sample_ids):
        graph = graph_items[sample_id]
        n_nodes = graph.x.shape[0]
        x_list.append(graph.x)
        edge_index_list.append(graph.edge_index + node_offset)
        edge_attr_list.append(graph.edge_attr)
        graph_index_list.append(torch.full((n_nodes,), graph_id, dtype=torch.long))
        node_offset += n_nodes
    return (
        torch.cat(x_list, dim=0).to(device),
        torch.cat(edge_index_list, dim=1).to(device),
        torch.cat(edge_attr_list, dim=0).to(device),
        torch.cat(graph_index_list, dim=0).to(device),
    )


def pool_graph_embeddings(node_z: Tensor, graph_index: Tensor, n_graphs: int) -> Tensor:
    pooled = torch.zeros((n_graphs, node_z.shape[1]), dtype=node_z.dtype, device=node_z.device)
    pooled.index_add_(0, graph_index, node_z)
    counts = torch.bincount(graph_index, minlength=n_graphs).to(node_z.dtype).unsqueeze(1)
    return pooled / counts.clamp_min(1.0)


def train_graph_autoencoder(
    graph_items: Dict[str, GraphItem],
    ordered_smiles: Sequence[str],
    representation_fit_idx: np.ndarray,
    output_dir: Path,
    use_all_raw_samples: bool,
    seed: int,
    save_detailed_artifacts: bool,
    validation_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, EdgeAwareGCNAutoencoder]:
    device = torch.device(DEVICE)
    sample_graph = graph_items[ordered_smiles[0]]
    node_dim = sample_graph.x.shape[1]
    edge_dim = sample_graph.edge_attr.shape[1]

    model = EdgeAwareGCNAutoencoder(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=AE_HIDDEN_DIM,
        embedding_dim=EMBEDDING_DIM,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PRETRAIN_LR, weight_decay=1e-5)

    train_ids = [ordered_smiles[i] for i in representation_fit_idx]
    all_ids = list(ordered_smiles)
    train_batch = pack_graph_batch(graph_items, train_ids, device)
    all_batch = pack_graph_batch(graph_items, all_ids, device)

    if use_all_raw_samples:
        eval_batch = train_batch
        eval_scope = "all_raw_samples"
    else:
        val_idx = validation_idx
        if val_idx is None or len(val_idx) == 0:
            raise ValueError("Strict inductive graph representation learning requires an independent validation graph subset.")
        val_ids = [ordered_smiles[i] for i in val_idx]
        eval_batch = pack_graph_batch(graph_items, val_ids, device)
        eval_scope = "validation_split"

    best_loss = float("inf")
    best_state = None
    patience_counter = 0
    history: List[dict] = []

    for epoch in range(1, GCN_EPOCHS + 1):
        model.train()
        train_x, train_edge_index, train_edge_attr, _ = train_batch
        train_node_z = model.encode_nodes(train_x, train_edge_index, train_edge_attr)
        train_rec = model.node_decoder(train_node_z)
        train_loss = F.mse_loss(train_rec, train_x)
        optimizer.zero_grad()
        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            eval_x, eval_edge_index, eval_edge_attr, _ = eval_batch
            eval_node_z = model.encode_nodes(eval_x, eval_edge_index, eval_edge_attr)
            eval_rec = model.node_decoder(eval_node_z)
            eval_loss = float(F.mse_loss(eval_rec, eval_x).cpu())

        history.append({
            "epoch": epoch,
            "train_node_reconstruction_mse": float(train_loss.detach().cpu()),
            "selection_node_reconstruction_mse": eval_loss,
            "selection_scope": eval_scope,
        })

        if eval_loss < best_loss - 1e-7:
            best_loss = eval_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PRETRAIN_PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("The GCN graph autoencoder failed to train.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_x, all_edge_index, all_edge_attr, all_graph_index = all_batch
        all_node_z = model.encode_nodes(all_x, all_edge_index, all_edge_attr)
        graph_embeddings = pool_graph_embeddings(
            all_node_z, all_graph_index, n_graphs=len(all_ids)
        ).cpu().numpy().astype(np.float32)

    if save_detailed_artifacts:
        pd.DataFrame(history).to_csv(
            output_dir / "graph_unsupervised_pretraining_history.csv",
            index=False,
            encoding="utf-8-sig",
        )
        metric_key = "best_all_raw_node_reconstruction_mse" if use_all_raw_samples else "best_validation_node_reconstruction_mse"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "node_dim": node_dim,
                "edge_dim": edge_dim,
                "hidden_dim": AE_HIDDEN_DIM,
                "embedding_dim": EMBEDDING_DIM,
                metric_key: best_loss,
                "use_all_raw_samples_for_unsupervised_pretraining": use_all_raw_samples,
                "representation_fit_n_graphs": int(len(representation_fit_idx)),
                "seed": int(seed),
            },
            output_dir / "graph_edge_aware_2layer_gcn.pt",
        )
    scope = "all-raw-sample" if use_all_raw_samples else "validation"
    if not history or history[-1]["epoch"] % max(1, PRINT_TRAINING_LOSS_EVERY_N_EPOCHS) != 0:
        last = history[-1]
    return graph_embeddings, model


def scale_embedding_by_reference_set(
    z_all: np.ndarray, reference_idx: np.ndarray
) -> Tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    scaler.fit(z_all[reference_idx])
    return scaler.transform(z_all).astype(np.float32), scaler


def prepare_graph_summary(
    tables: dict,
    ordered_smiles: Sequence[str],
    reference_idx: np.ndarray,
) -> Tuple[np.ndarray, TabularPreprocessor]:
    summary = tables["graph_summary"].set_index("Sample_ID").loc[list(ordered_smiles)]
    x = summary[tables["graph_summary_cols"]].to_numpy(dtype=np.float32)
    preprocessor = fit_tabular_preprocessor(x[reference_idx])
    return preprocessor.transform(x), preprocessor


def build_modality_arrays(
    graph_embedding: np.ndarray,
    graph_summary: np.ndarray,
    rdkit_embedding: Optional[np.ndarray],
    bob_embedding: Optional[np.ndarray],
    use_graph: bool,
    use_rdkit: bool,
    use_bob: bool,
) -> Dict[str, np.ndarray]:
    modalities: Dict[str, np.ndarray] = {}
    if use_graph:
        modalities["graph"] = np.hstack([graph_embedding, graph_summary]).astype(np.float32)
    if use_rdkit:
        if rdkit_embedding is None:
            raise RuntimeError("The current input scenario requires RDKit features, but no RDKit representation was generated.")
        modalities["rdkit"] = rdkit_embedding.astype(np.float32)
    if use_bob:
        if bob_embedding is None:
            raise RuntimeError("The current input scenario requires BoB features, but no BoB representation was generated.")
        modalities["bob"] = bob_embedding.astype(np.float32)
    if not modalities:
        raise RuntimeError("No input modality was selected.")
    return modalities


def flatten_modalities(modalities: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    ordered_names = [name for name in ("graph", "rdkit", "bob") if name in modalities]
    matrices = [modalities[name] for name in ordered_names]
    names: List[str] = []
    for name, mat in zip(ordered_names, matrices):
        names.extend([f"{name}_{i + 1:03d}" for i in range(mat.shape[1])])
    return np.hstack(matrices).astype(np.float32), names


def build_interpretable_flat_feature_names(
    modalities: Dict[str, np.ndarray],
    graph_summary_cols: Sequence[str],
) -> List[str]:
    names: List[str] = []
    if "graph" in modalities:
        graph_dim = int(modalities["graph"].shape[1])
        n_summary = len(graph_summary_cols)
        n_gcn = graph_dim - n_summary
        if n_gcn < 0:
            raise ValueError("The graph-modality dimension is smaller than the number of Graph_Summary features, so SHAP feature names cannot be generated.")
        names.extend([f"Graph_GCN_Embedding_{i + 1:03d}" for i in range(n_gcn)])
        names.extend([f"Graph_Summary__{column}" for column in graph_summary_cols])
    if "rdkit" in modalities:
        names.extend(
            [f"RDKit_ResidualMLP_Embedding_{i + 1:03d}" for i in range(modalities["rdkit"].shape[1])]
        )
    if "bob" in modalities:
        names.extend(
            [f"BoB_ResidualMLP_Embedding_{i + 1:03d}" for i in range(modalities["bob"].shape[1])]
        )
    expected = sum(values.shape[1] for values in modalities.values())
    if len(names) != expected:
        raise RuntimeError("The number of SHAP feature names does not match the fused input dimension.")
    return names


def _make_unique_original_feature_names(
    names: Sequence[str],
    groups: Sequence[str],
) -> List[str]:
    counts: Dict[str, int] = {}
    for name in names:
        counts[str(name)] = counts.get(str(name), 0) + 1
    unique: List[str] = []
    for name, group in zip(names, groups):
        name = str(name)
        unique.append(name if counts[name] == 1 else f"{name} [{group}]")
    return unique


def build_original_feature_shap_metadata(
    ordered_sample_ids: Sequence[str],
    graph_summary_raw: np.ndarray,
    graph_summary_preprocessor: TabularPreprocessor,
    graph_items: Dict[str, GraphItem],
    atom_scaler: StandardScaler,
    edge_scaler: StandardScaler,
    graph_summary_cols: Sequence[str],
    atom_cols: Sequence[str],
    edge_cols: Sequence[str],
    use_rdkit: bool,
    rdkit_raw: Optional[np.ndarray],
    rdkit_preprocessor: Optional[TabularPreprocessor],
    rdkit_cols: Sequence[str],
    use_bob: bool,
    bob_raw: Optional[np.ndarray],
    bob_preprocessor: Optional[TabularPreprocessor],
    bob_cols: Sequence[str],
) -> Tuple[List[str], List[str], np.ndarray]:
    names: List[str] = []
    groups: List[str] = []
    display_blocks: List[np.ndarray] = []

    summary_display = graph_summary_preprocessor.imputer.transform(graph_summary_raw).astype(np.float32)
    names.extend([str(c) for c in graph_summary_cols])
    groups.extend(["Graph summary"] * len(graph_summary_cols))
    display_blocks.append(summary_display)

    node_display_rows: List[np.ndarray] = []
    edge_display_rows: List[np.ndarray] = []
    for sample_id in ordered_sample_ids:
        graph = graph_items[sample_id]
        node_raw = atom_scaler.inverse_transform(graph.x.detach().cpu().numpy())
        edge_raw = edge_scaler.inverse_transform(graph.edge_attr.detach().cpu().numpy())
        node_display_rows.append(np.mean(node_raw, axis=0).astype(np.float32))
        edge_display_rows.append(np.mean(edge_raw, axis=0).astype(np.float32))
    node_display = np.vstack(node_display_rows).astype(np.float32)
    edge_display = np.vstack(edge_display_rows).astype(np.float32)
    names.extend([str(c) for c in atom_cols])
    groups.extend(["Graph node feature"] * len(atom_cols))
    display_blocks.append(node_display)
    names.extend([str(c) for c in edge_cols])
    groups.extend(["Graph edge feature"] * len(edge_cols))
    display_blocks.append(edge_display)

    if use_rdkit:
        if rdkit_raw is None or rdkit_preprocessor is None:
            raise RuntimeError("The data or preprocessor required for original-feature RDKit SHAP analysis is missing.")
        display_blocks.append(rdkit_preprocessor.imputer.transform(rdkit_raw).astype(np.float32))
        names.extend([str(c) for c in rdkit_cols])
        groups.extend(["RDKit descriptor"] * len(rdkit_cols))

    if use_bob:
        if bob_raw is None or bob_preprocessor is None:
            raise RuntimeError("The data or preprocessor required for original-feature BoB SHAP analysis is missing.")
        display_blocks.append(bob_preprocessor.imputer.transform(bob_raw).astype(np.float32))
        names.extend([str(c) for c in bob_cols])
        groups.extend(["BoB descriptor"] * len(bob_cols))

    if not display_blocks:
        raise RuntimeError("No original-feature SHAP data were constructed.")
    names = _make_unique_original_feature_names(names, groups)
    display_matrix = np.hstack(display_blocks).astype(np.float32)
    if display_matrix.shape[1] != len(names) or len(names) != len(groups):
        raise RuntimeError("The dimensions of the original-feature SHAP names, groups, and value matrix are inconsistent.")
    return names, groups, display_matrix


class ResNetRegressor(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_blocks: int,
        output_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.output_layer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.input_layer(x)
        for block in self.blocks:
            h = block(h)
        return self.output_layer(h)


class RealFormerClassifier(nn.Module):

    def __init__(self, modality_dims: Dict[str, int], n_classes: int, realformer_encoder_cls) -> None:
        super().__init__()
        self.modality_order = [name for name in ("graph", "rdkit", "bob") if name in modality_dims]
        self.modality_dims = dict(modality_dims)
        self.projectors = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(modality_dims[name], REALFORMER_D_MODEL),
                    nn.LayerNorm(REALFORMER_D_MODEL),
                    nn.GELU(),
                )
                for name in self.modality_order
            }
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, REALFORMER_D_MODEL))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        self.encoder = realformer_encoder_cls(
            d_model=REALFORMER_D_MODEL,
            num_heads=REALFORMER_HEADS,
            expansion_factor=2,
            dropout=DROPOUT,
            num_layers=REALFORMER_LAYERS,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(REALFORMER_D_MODEL),
            nn.Dropout(DROPOUT),
            nn.Linear(REALFORMER_D_MODEL, n_classes),
        )

    def forward(self, inputs: Dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
        batch_size = next(iter(inputs.values())).shape[0]
        tokens = [self.cls_token.expand(batch_size, -1, -1)]
        for name in self.modality_order:
            tokens.append(self.projectors[name](inputs[name]).unsqueeze(1))
        encoded = self.encoder(torch.cat(tokens, dim=1))
        cls_embedding = encoded[:, 0, :]
        return self.classifier(cls_embedding), cls_embedding

@dataclass


class SingleTargetRegressionPreprocessor:

    scaler: StandardScaler

    def transform(self, y: np.ndarray) -> np.ndarray:
        values = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        return self.scaler.transform(values).reshape(-1).astype(np.float32)

    def inverse_transform(self, y_scaled: np.ndarray) -> np.ndarray:
        values = np.asarray(y_scaled, dtype=np.float32).reshape(-1, 1)
        return self.scaler.inverse_transform(values).reshape(-1).astype(np.float32)


def fit_single_target_regression_preprocessor(
    y_train_observed: np.ndarray,
    target_name: str,
) -> SingleTargetRegressionPreprocessor:
    values = np.asarray(y_train_observed, dtype=np.float32).reshape(-1, 1)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError(f"Regression target '{target_name}' does not have enough valid labels in the training subset.")
    scaler = StandardScaler()
    scaler.fit(values)
    return SingleTargetRegressionPreprocessor(scaler=scaler)


def safe_filename_component(value: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", str(value)).strip("._")
    return cleaned[:120] or "unnamed_target"


def compute_class_weights(y_train: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    weights = np.zeros(n_classes, dtype=np.float32)
    present = counts > 0
    if not present.any():
        raise ValueError("The training subset contains no valid classification labels.")
    weights[present] = counts[present].sum() / (present.sum() * counts[present])
    return weights


def masked_huber_loss(prediction: Tensor, target: Tensor, observed_mask: Tensor) -> Tensor:
    elementwise_loss = F.smooth_l1_loss(prediction, target, reduction="none", beta=HUBER_BETA)
    mask = observed_mask.to(dtype=elementwise_loss.dtype)
    return (elementwise_loss * mask).sum() / mask.sum().clamp_min(1.0)


def get_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            recall_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    try:
        if len(np.unique(y_true)) == y_prob.shape[1]:
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
        else:
            metrics["roc_auc_ovr_macro"] = np.nan
    except ValueError:
        metrics["roc_auc_ovr_macro"] = np.nan
    return metrics


def get_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Sequence[str],
) -> pd.DataFrame:
    rows = []
    for j, target in enumerate(target_names):
        observed = np.isfinite(y_true[:, j])
        yt = y_true[observed, j]
        yp = y_pred[observed, j]
        if len(yt) == 0:
            rows.append({"target": target, "n_test_observed": 0, "MAE": np.nan, "RMSE": np.nan, "R2": np.nan})
            continue
        r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.var(yt) > 0 else np.nan
        rows.append(
            {
                "target": target,
                "n_test_observed": int(len(yt)),
                "MAE": float(mean_absolute_error(yt, yp)),
                "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
                "R2": r2,
            }
        )
    output = pd.DataFrame(rows)
    mean_row = pd.DataFrame(
        [{
            "target": "__MEAN_ACROSS_TARGETS__",
            "n_test_observed": int(np.isfinite(y_true).sum()),
            "MAE": output["MAE"].mean(skipna=True),
            "RMSE": output["RMSE"].mean(skipna=True),
            "R2": output["R2"].mean(skipna=True),
        }]
    )
    return pd.concat([output, mean_row], ignore_index=True)


def train_realformer_classifier(
    modalities: Dict[str, np.ndarray],
    y_class: np.ndarray,
    split: Dict[str, np.ndarray],
    output_dir: Path,
    seed: int,
    save_detailed_artifacts: bool,
) -> Tuple[RealFormerClassifier, np.ndarray, np.ndarray, dict]:
    realformer_encoder_cls = import_realformer_encoder(REALFORMER_DIR)
    device = torch.device(DEVICE)
    n_classes = 5
    modality_dims = {name: values.shape[1] for name, values in modalities.items()}
    model = RealFormerClassifier(modality_dims, n_classes, realformer_encoder_cls).to(device)

    data_tensors = {
        name: torch.as_tensor(values, dtype=torch.float32, device=device)
        for name, values in modalities.items()
    }
    y_tensor = torch.as_tensor(y_class, dtype=torch.long, device=device)
    class_weights = compute_class_weights(y_class[split["train"]], n_classes=n_classes)
    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CLASSIFICATION_LR, weight_decay=CLASSIFICATION_WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0
    rng = np.random.default_rng(seed)
    history: List[dict] = []

    for epoch in range(1, CLASSIFICATION_EPOCHS + 1):
        model.train()
        shuffled = rng.permutation(split["train"])
        train_losses: List[float] = []
        for start in range(0, len(shuffled), CLASSIFICATION_BATCH_SIZE):
            batch_idx = torch.as_tensor(shuffled[start:start + CLASSIFICATION_BATCH_SIZE], dtype=torch.long, device=device)
            batch_inputs = {name: tensor[batch_idx] for name, tensor in data_tensors.items()}
            logits, _ = model(batch_inputs)
            loss = criterion(logits, y_tensor[batch_idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_idx = torch.as_tensor(split["val"], dtype=torch.long, device=device)
        with torch.no_grad():
            val_inputs = {name: tensor[val_idx] for name, tensor in data_tensors.items()}
            val_logits, _ = model(val_inputs)
            val_loss = float(criterion(val_logits, y_tensor[val_idx]).detach().cpu())

        row = {"epoch": epoch, "train_cross_entropy": float(np.mean(train_losses)), "validation_cross_entropy": val_loss}
        history.append(row)

        if val_loss < best_val_loss - 1e-7:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= CLASSIFICATION_PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("The RealFormer classifier failed to train.")
    model.load_state_dict(best_state)
    model.eval()
    all_idx = torch.arange(len(y_class), dtype=torch.long, device=device)
    with torch.no_grad():
        all_inputs = {name: tensor[all_idx] for name, tensor in data_tensors.items()}
        logits_all, cls_embeddings = model(all_inputs)
        class_prob_all = F.softmax(logits_all, dim=1).cpu().numpy().astype(np.float32)
        cls_embeddings = cls_embeddings.cpu().numpy().astype(np.float32)

    if save_detailed_artifacts:
        pd.DataFrame(history).to_csv(output_dir / "classification_realformer_training_history.csv", index=False, encoding="utf-8-sig")
        torch.save(
            {
                "state_dict": model.state_dict(),
                "modality_dims": modality_dims,
                "modality_order": model.modality_order,
                "n_classes": n_classes,
                "best_validation_cross_entropy": best_val_loss,
                "best_epoch": best_epoch,
                "seed": int(seed),
            },
            output_dir / "classification_realformer.pt",
        )

    if not history or history[-1]["epoch"] % max(1, PRINT_TRAINING_LOSS_EVERY_N_EPOCHS) != 0:
        last = history[-1]
    return model, class_prob_all, cls_embeddings, {
        "best_epoch": int(best_epoch),
        "best_validation_cross_entropy": float(best_val_loss),
        "n_classes": n_classes,
    }


def train_single_target_resnet_regressor(
    x_flat: np.ndarray,
    y_target_raw: np.ndarray,
    target_name: str,
    split: Dict[str, np.ndarray],
    output_dir: Path,
    seed: int,
    target_index: int,
    save_detailed_artifacts: bool,
) -> Tuple[ResNetRegressor, np.ndarray, dict]:
    target_safe_name = safe_filename_component(target_name)
    model_seed = int(seed + 100_000 + target_index)
    set_seed(model_seed)
    device = torch.device(DEVICE)

    y_target_raw = np.asarray(y_target_raw, dtype=np.float32).reshape(-1)
    observed = np.isfinite(y_target_raw)
    train_idx = np.asarray(split["train"], dtype=int)
    val_idx = np.asarray(split["val"], dtype=int)
    target_train_idx = train_idx[observed[train_idx]]
    target_val_idx = val_idx[observed[val_idx]]

    if len(target_train_idx) < 1:
        raise ValueError(
            f"[Seed {seed}] Regression target '{target_name}' has no valid labels in the training subset and cannot be trained."
        )

    target_preprocessor = fit_single_target_regression_preprocessor(
        y_target_raw[target_train_idx], target_name
    )
    y_scaled = np.full(len(y_target_raw), np.nan, dtype=np.float32)
    y_scaled[observed] = target_preprocessor.transform(y_target_raw[observed])

    if len(target_val_idx) > 0:
        selection_idx = target_val_idx
        selection_scope = "validation"
    else:
        selection_idx = target_train_idx
        selection_scope = "train_fallback_no_validation_labels"

    model = ResNetRegressor(
        input_dim=x_flat.shape[1],
        hidden_dim=RESNET_HIDDEN_DIM,
        n_blocks=RESNET_NUM_BLOCKS,
        output_dim=1,
        dropout=DROPOUT,
    ).to(device)
    x_tensor = torch.as_tensor(x_flat, dtype=torch.float32, device=device)
    y_tensor = torch.as_tensor(
        np.nan_to_num(y_scaled, nan=0.0), dtype=torch.float32, device=device
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=REGRESSION_LR, weight_decay=REGRESSION_WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    patience_counter = 0
    rng = np.random.default_rng(model_seed)
    history: List[dict] = []

    for epoch in range(1, REGRESSION_EPOCHS + 1):
        model.train()
        shuffled = rng.permutation(target_train_idx)
        train_losses: List[float] = []
        for start in range(0, len(shuffled), REGRESSION_BATCH_SIZE):
            batch_values = shuffled[start:start + REGRESSION_BATCH_SIZE]
            batch_idx = torch.as_tensor(batch_values, dtype=torch.long, device=device)
            prediction = model(x_tensor[batch_idx]).squeeze(1)
            loss = F.smooth_l1_loss(
                prediction,
                y_tensor[batch_idx],
                reduction="mean",
                beta=HUBER_BETA,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        selection_tensor = torch.as_tensor(selection_idx, dtype=torch.long, device=device)
        with torch.no_grad():
            selection_prediction = model(x_tensor[selection_tensor]).squeeze(1)
            selection_loss = float(
                F.smooth_l1_loss(
                    selection_prediction,
                    y_tensor[selection_tensor],
                    reduction="mean",
                    beta=HUBER_BETA,
                ).detach().cpu()
            )

        row = {
            "epoch": epoch,
            "train_huber": float(np.mean(train_losses)),
            "selection_huber": selection_loss,
            "selection_scope": selection_scope,
            "n_train_observed": int(len(target_train_idx)),
            "n_validation_observed": int(len(target_val_idx)),
        }
        history.append(row)

        if selection_loss < best_val_loss - 1e-7:
            best_val_loss = selection_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= REGRESSION_PATIENCE:
                break

    if best_state is None:
        raise RuntimeError(f"The ResNet regressor failed to train for target '{target_name}'.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prediction_scaled = model(x_tensor).squeeze(1).cpu().numpy().astype(np.float32)
    prediction_raw = target_preprocessor.inverse_transform(prediction_scaled)

    if save_detailed_artifacts:
        pd.DataFrame(history).to_csv(
            output_dir / f"regression_target_{target_safe_name}_training_history.csv",
            index=False,
            encoding="utf-8-sig",
        )
        joblib.dump(
            target_preprocessor,
            output_dir / f"regression_target_{target_safe_name}_target_preprocessor.joblib",
        )
        torch.save(
            {
                "state_dict": model.state_dict(),
                "input_dim": int(x_flat.shape[1]),
                "output_dim": 1,
                "target_name": str(target_name),
                "target_index": int(target_index),
                "resnet_hidden_dim": RESNET_HIDDEN_DIM,
                "resnet_num_blocks": RESNET_NUM_BLOCKS,
                "best_selection_huber": best_val_loss,
                "selection_scope": selection_scope,
                "best_epoch": best_epoch,
                "seed": int(seed),
                "model_seed": model_seed,
                "n_train_observed": int(len(target_train_idx)),
                "n_validation_observed": int(len(target_val_idx)),
            },
            output_dir / f"regression_target_{target_safe_name}_resnet.pt",
        )

    if not history or history[-1]["epoch"] % max(1, PRINT_TRAINING_LOSS_EVERY_N_EPOCHS) != 0:
        last = history[-1]
    return model, prediction_raw, {
        "target_name": str(target_name),
        "target_index": int(target_index),
        "best_epoch": int(best_epoch),
        "best_selection_huber": float(best_val_loss),
        "selection_scope": selection_scope,
        "n_train_observed": int(len(target_train_idx)),
        "n_validation_observed": int(len(target_val_idx)),
        "model_seed": model_seed,
        "target_scaler_mean": float(target_preprocessor.scaler.mean_[0]),
        "target_scaler_scale": float(target_preprocessor.scaler.scale_[0]),
    }


def train_individual_resnet_regressors(
    x_flat: np.ndarray,
    y_reg_raw: np.ndarray,
    target_names: Sequence[str],
    split: Dict[str, np.ndarray],
    output_dir: Path,
    seed: int,
    save_detailed_artifacts: bool,
) -> Tuple[np.ndarray, Dict[str, dict]]:
    if y_reg_raw.ndim != 2 or y_reg_raw.shape[1] != len(target_names):
        raise ValueError("The number of columns in the regression label matrix does not match the number of regression target names.")

    all_predictions = np.full(y_reg_raw.shape, np.nan, dtype=np.float32)
    target_infos: Dict[str, dict] = {}
    for target_index, target_name in enumerate(target_names):
        _, target_prediction, target_info = train_single_target_resnet_regressor(
            x_flat=x_flat,
            y_target_raw=y_reg_raw[:, target_index],
            target_name=str(target_name),
            split=split,
            output_dir=output_dir,
            seed=seed,
            target_index=target_index,
            save_detailed_artifacts=save_detailed_artifacts,
        )
        all_predictions[:, target_index] = target_prediction
        target_infos[str(target_name)] = target_info

    return all_predictions, target_infos

@dataclass


class SharedFeatureBundle:

    modalities: Dict[str, np.ndarray]
    x_flat: np.ndarray
    flat_feature_names: List[str]
    pretraining_info: Dict[str, object]

    graph_items: Dict[str, GraphItem]
    graph_autoencoder: EdgeAwareGCNAutoencoder
    graph_embedding_scaler: StandardScaler
    graph_summary_scaled: np.ndarray
    rdkit_autoencoder: Optional[ResidualMLPAutoencoder]
    rdkit_embedding_scaler: Optional[StandardScaler]
    rdkit_scaled: Optional[np.ndarray]
    bob_autoencoder: Optional[ResidualMLPAutoencoder]
    bob_embedding_scaler: Optional[StandardScaler]
    bob_scaled: Optional[np.ndarray]

    raw_shap_feature_names: List[str]
    raw_shap_feature_groups: List[str]
    raw_shap_display_values: np.ndarray


def prepare_shared_unsupervised_features(
    tables: dict,
    ordered_sample_ids: Sequence[str],
    metadata: pd.DataFrame,
    use_graph: bool,
    use_rdkit: bool,
    use_bob: bool,
) -> SharedFeatureBundle:
    if not USE_ALL_RAW_SAMPLES_FOR_UNSUPERVISED_PRETRAINING:
        raise ValueError(
            "This implementation requires front-end feature processing to run only once; therefore, "
            "USE_ALL_RAW_SAMPLES_FOR_UNSUPERVISED_PRETRAINING must be set to True."
        )

    set_seed(PRETRAINING_RANDOM_SEED)
    reference_idx = np.arange(len(ordered_sample_ids), dtype=np.int64)
    pretrain_output_dir = OUTPUT_DIR / "unsupervised_pretraining_once"
    if SAVE_DETAILED_ARTIFACTS:
        pretrain_output_dir.mkdir(parents=True, exist_ok=True)

    graph_summary_frame = tables["graph_summary"].set_index("Sample_ID").loc[list(ordered_sample_ids)]
    graph_summary_raw = graph_summary_frame[tables["graph_summary_cols"]].to_numpy(dtype=np.float32)
    graph_summary_scaled, graph_summary_preprocessor = prepare_graph_summary(
        tables, ordered_sample_ids, reference_idx
    )
    graph_items, atom_scaler, atom_imputer, edge_scaler, edge_imputer = build_graph_items(
        tables, ordered_sample_ids, reference_idx
    )

    graph_embedding_raw, graph_autoencoder = train_graph_autoencoder(
        graph_items=graph_items,
        ordered_smiles=ordered_sample_ids,
        representation_fit_idx=reference_idx,
        output_dir=pretrain_output_dir,
        use_all_raw_samples=True,
        seed=PRETRAINING_RANDOM_SEED,
        save_detailed_artifacts=SAVE_DETAILED_ARTIFACTS,
        validation_idx=None,
    )
    graph_embedding, graph_embedding_scaler = scale_embedding_by_reference_set(graph_embedding_raw, reference_idx)

    rdkit_raw: Optional[np.ndarray] = None
    rdkit_scaled: Optional[np.ndarray] = None
    rdkit_embedding: Optional[np.ndarray] = None
    rdkit_autoencoder: Optional[ResidualMLPAutoencoder] = None
    rdkit_preprocessor: Optional[TabularPreprocessor] = None
    rdkit_embedding_scaler: Optional[StandardScaler] = None
    if use_rdkit:
        rdkit_frame = tables["rdkit"].set_index("Sample_ID").loc[list(ordered_sample_ids)]
        rdkit_raw = rdkit_frame[tables["rdkit_cols"]].to_numpy(dtype=np.float32)
        rdkit_embedding_raw, rdkit_autoencoder, rdkit_preprocessor = train_tabular_autoencoder(
            x_all=rdkit_raw,
            representation_fit_idx=reference_idx,
            modality_name="rdkit",
            output_dir=pretrain_output_dir,
            use_all_raw_samples=True,
            seed=PRETRAINING_RANDOM_SEED,
            save_detailed_artifacts=SAVE_DETAILED_ARTIFACTS,
            validation_idx=None,
        )
        rdkit_embedding, rdkit_embedding_scaler = scale_embedding_by_reference_set(rdkit_embedding_raw, reference_idx)
        rdkit_scaled = rdkit_preprocessor.transform(rdkit_raw)

    bob_raw: Optional[np.ndarray] = None
    bob_scaled: Optional[np.ndarray] = None
    bob_embedding: Optional[np.ndarray] = None
    bob_autoencoder: Optional[ResidualMLPAutoencoder] = None
    bob_preprocessor: Optional[TabularPreprocessor] = None
    bob_embedding_scaler: Optional[StandardScaler] = None
    if use_bob:
        bob_frame = tables["bob"].set_index("Sample_ID").loc[list(ordered_sample_ids)]
        bob_raw = bob_frame[tables["bob_cols"]].to_numpy(dtype=np.float32)
        bob_embedding_raw, bob_autoencoder, bob_preprocessor = train_tabular_autoencoder(
            x_all=bob_raw,
            representation_fit_idx=reference_idx,
            modality_name="bob",
            output_dir=pretrain_output_dir,
            use_all_raw_samples=True,
            seed=PRETRAINING_RANDOM_SEED,
            save_detailed_artifacts=SAVE_DETAILED_ARTIFACTS,
            validation_idx=None,
        )
        bob_embedding, bob_embedding_scaler = scale_embedding_by_reference_set(bob_embedding_raw, reference_idx)
        bob_scaled = bob_preprocessor.transform(bob_raw)

    modalities = build_modality_arrays(
        graph_embedding=graph_embedding,
        graph_summary=graph_summary_scaled,
        rdkit_embedding=rdkit_embedding,
        bob_embedding=bob_embedding,
        use_graph=use_graph,
        use_rdkit=use_rdkit,
        use_bob=use_bob,
    )
    x_flat, _ = flatten_modalities(modalities)
    flat_feature_names = build_interpretable_flat_feature_names(
        modalities=modalities,
        graph_summary_cols=tables["graph_summary_cols"],
    )
    raw_shap_feature_names, raw_shap_feature_groups, raw_shap_display_values = (
        build_original_feature_shap_metadata(
            ordered_sample_ids=ordered_sample_ids,
            graph_summary_raw=graph_summary_raw,
            graph_summary_preprocessor=graph_summary_preprocessor,
            graph_items=graph_items,
            atom_scaler=atom_scaler,
            edge_scaler=edge_scaler,
            graph_summary_cols=tables["graph_summary_cols"],
            atom_cols=tables["atom_cols"],
            edge_cols=tables["edge_cols"],
            use_rdkit=use_rdkit,
            rdkit_raw=rdkit_raw,
            rdkit_preprocessor=rdkit_preprocessor,
            rdkit_cols=tables["rdkit_cols"],
            use_bob=use_bob,
            bob_raw=bob_raw,
            bob_preprocessor=bob_preprocessor,
            bob_cols=tables["bob_cols"],
        )
    )

    pretraining_info: Dict[str, object] = {
        "pretraining_random_seed": int(PRETRAINING_RANDOM_SEED),
        "n_raw_samples": int(len(ordered_sample_ids)),
        "use_all_raw_samples_for_unsupervised_pretraining": True,
        "selected_modalities": list(modalities.keys()),
        "flat_input_dim": int(x_flat.shape[1]),
        "raw_shap_input_dim": int(len(raw_shap_feature_names)),
        "raw_shap_feature_space": "original graph summary/node/edge + original RDKit/BoB descriptors",
    }
    if SAVE_DETAILED_ARTIFACTS:
        joblib.dump(graph_summary_preprocessor, pretrain_output_dir / "graph_summary_preprocessor.joblib")
        joblib.dump(
            {
                "atom_scaler": atom_scaler,
                "atom_imputer": atom_imputer,
                "edge_scaler": edge_scaler,
                "edge_imputer": edge_imputer,
                "atom_feature_columns": tables["atom_cols"],
                "edge_feature_columns": tables["edge_cols"],
            },
            pretrain_output_dir / "graph_feature_preprocessors.joblib",
        )
        joblib.dump(graph_embedding_scaler, pretrain_output_dir / "graph_embedding_scaler.joblib")
        if rdkit_preprocessor is not None:
            joblib.dump(rdkit_preprocessor, pretrain_output_dir / "rdkit_preprocessor.joblib")
            joblib.dump(rdkit_embedding_scaler, pretrain_output_dir / "rdkit_embedding_scaler.joblib")
        if bob_preprocessor is not None:
            joblib.dump(bob_preprocessor, pretrain_output_dir / "bob_preprocessor.joblib")
            joblib.dump(bob_embedding_scaler, pretrain_output_dir / "bob_embedding_scaler.joblib")
        feature_table = pd.DataFrame(x_flat, columns=flat_feature_names)
        feature_table.insert(0, "SMILES", metadata["SMILES"].to_numpy())
        feature_table.insert(0, "Abberivations", metadata["Abberivations"].to_numpy())
        feature_table.insert(0, "Sample_ID", list(ordered_sample_ids))
        feature_table.to_csv(pretrain_output_dir / "final_shared_molecular_features.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(
            raw_shap_display_values, columns=raw_shap_feature_names
        ).assign(
            Sample_ID=list(ordered_sample_ids),
            SMILES=metadata["SMILES"].to_numpy(),
            Abberivations=metadata["Abberivations"].to_numpy(),
        ).to_csv(pretrain_output_dir / "original_feature_shap_display_values.csv", index=False, encoding="utf-8-sig")
        save_json(pretraining_info, pretrain_output_dir / "pretraining_protocol.json")

    return SharedFeatureBundle(
        modalities=modalities,
        x_flat=x_flat,
        flat_feature_names=flat_feature_names,
        pretraining_info=pretraining_info,
        graph_items=graph_items,
        graph_autoencoder=graph_autoencoder,
        graph_embedding_scaler=graph_embedding_scaler,
        graph_summary_scaled=graph_summary_scaled,
        rdkit_autoencoder=rdkit_autoencoder,
        rdkit_embedding_scaler=rdkit_embedding_scaler,
        rdkit_scaled=rdkit_scaled,
        bob_autoencoder=bob_autoencoder,
        bob_embedding_scaler=bob_embedding_scaler,
        bob_scaled=bob_scaled,
        raw_shap_feature_names=raw_shap_feature_names,
        raw_shap_feature_groups=raw_shap_feature_groups,
        raw_shap_display_values=raw_shap_display_values,
    )


def _format_float(value: object, digits: int = 6) -> str:
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return "NA"
    return "NA" if not np.isfinite(value_float) else f"{value_float:.{digits}f}"


def append_text_and_flush(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


def evaluate_single_target_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_name: str,
    split_label: str,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float32).reshape(-1)
    observed = np.isfinite(y_true) & np.isfinite(y_pred)
    yt = y_true[observed]
    yp = y_pred[observed]
    if len(yt) == 0:
        return {
            "target": str(target_name),
            f"n_{split_label}_observed": 0,
            "MAE": np.nan,
            "RMSE": np.nan,
            "R2": np.nan,
        }
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.var(yt) > 0 else np.nan
    return {
        "target": str(target_name),
        f"n_{split_label}_observed": int(len(yt)),
        "MAE": float(mean_absolute_error(yt, yp)),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "R2": r2,
    }


def _save_task_split_assignment(
    output_dir: Path,
    split: Dict[str, np.ndarray],
    ordered_sample_ids: Sequence[str],
    metadata: pd.DataFrame,
) -> None:
    labels = np.full(len(ordered_sample_ids), "", dtype=object)
    labels[split["train"]] = "train"
    labels[split["val"]] = "validation"
    labels[split["test"]] = "test"
    pd.DataFrame(
        {
            "Sample_ID": list(ordered_sample_ids),
            "SMILES": metadata["SMILES"].to_numpy(),
            "Abberivations": metadata["Abberivations"].to_numpy(),
            "split": labels,
        }
    ).to_csv(output_dir / "split_assignment.csv", index=False, encoding="utf-8-sig")


def _require_fixed_regression_seeds(target_names: Sequence[str]) -> None:
    actual = [str(name) for name in target_names]
    missing = [name for name in actual if name not in FIXED_REGRESSION_SPLIT_SEEDS]
    extra = [name for name in FIXED_REGRESSION_SPLIT_SEEDS if name not in actual]
    if missing or extra:
        message = []
        if missing:
            message.append(f"Fixed split seeds are missing for the following regression targets: {missing}")
        if extra:
            message.append(f"FIXED_REGRESSION_SPLIT_SEEDS contains targets that were not found in the regression table: {extra}")
        raise ValueError("; ".join(message))


def train_fixed_classification(
    shared_features: SharedFeatureBundle,
    y_class: np.ndarray,
    ordered_sample_ids: Sequence[str],
    metadata: pd.DataFrame,
) -> Dict[str, object]:
    split_seed = int(FIXED_CLASSIFICATION_SPLIT_SEED)
    task_dir = OUTPUT_DIR / f"classification_fixed_split_seed_{split_seed}"
    task_dir.mkdir(parents=True, exist_ok=True)
    split = make_split_indices(y_class, split_seed)
    _save_task_split_assignment(task_dir, split, ordered_sample_ids, metadata)

    set_seed(split_seed)
    model, class_prob_all, cls_embedding_all, model_info = train_realformer_classifier(
        modalities=shared_features.modalities,
        y_class=y_class,
        split=split,
        output_dir=task_dir,
        seed=split_seed,
        save_detailed_artifacts=SAVE_DETAILED_ARTIFACTS,
    )
    test_idx = split["test"]
    test_pred = class_prob_all[test_idx].argmax(axis=1)
    test_metrics = get_classification_metrics(
        y_class[test_idx], test_pred, class_prob_all[test_idx]
    )
    return {
        "selected_seed": split_seed,
        "split": split,
        "test_metrics": test_metrics,
        "probabilities_all": class_prob_all,
        "cls_embeddings_all": cls_embedding_all,
        "model_info": model_info,
        "model": model,
        "task_dir": task_dir,
    }


def train_fixed_single_target_regression(
    x_flat: np.ndarray,
    y_target: np.ndarray,
    target_name: str,
    target_index: int,
    ordered_sample_ids: Sequence[str],
    metadata: pd.DataFrame,
) -> Dict[str, object]:
    if target_name not in FIXED_REGRESSION_SPLIT_SEEDS:
        raise KeyError(f"No fixed split seed is configured for regression target '{target_name}'.")
    split_seed = int(FIXED_REGRESSION_SPLIT_SEEDS[target_name])
    target_safe = safe_filename_component(target_name)
    task_dir = OUTPUT_DIR / f"regression_{target_safe}_fixed_split_seed_{split_seed}"
    task_dir.mkdir(parents=True, exist_ok=True)
    split = make_regression_split_indices(y_target, split_seed)
    _save_task_split_assignment(task_dir, split, ordered_sample_ids, metadata)

    model, prediction_all, model_info = train_single_target_resnet_regressor(
        x_flat=x_flat,
        y_target_raw=y_target,
        target_name=target_name,
        split=split,
        output_dir=task_dir,
        seed=split_seed,
        target_index=target_index,
        save_detailed_artifacts=SAVE_DETAILED_ARTIFACTS,
    )
    test_metrics = evaluate_single_target_regression(
        y_true=y_target[split["test"]],
        y_pred=prediction_all[split["test"]],
        target_name=target_name,
        split_label="test",
    )
    return {
        "target": target_name,
        "target_index": int(target_index),
        "selected_seed": split_seed,
        "split": split,
        "test_metrics": test_metrics,
        "prediction_all": prediction_all,
        "model_info": model_info,
        "model": model,
        "task_dir": task_dir,
    }


class _RawOriginalFeatureBase(nn.Module):

    def __init__(
        self,
        shared_features: SharedFeatureBundle,
        sample_id: str,
    ) -> None:
        super().__init__()
        self.shared_features = shared_features
        graph = shared_features.graph_items[sample_id]
        self.register_buffer("edge_index", graph.edge_index.detach().clone().long())
        self.use_rdkit = shared_features.rdkit_autoencoder is not None
        self.use_bob = shared_features.bob_autoencoder is not None

        self.graph_autoencoder = shared_features.graph_autoencoder
        self.graph_autoencoder.eval()
        for parameter in self.graph_autoencoder.parameters():
            parameter.requires_grad_(False)
        self.register_buffer(
            "graph_embedding_mean",
            torch.as_tensor(shared_features.graph_embedding_scaler.mean_, dtype=torch.float32),
        )
        self.register_buffer(
            "graph_embedding_scale",
            torch.as_tensor(shared_features.graph_embedding_scaler.scale_, dtype=torch.float32),
        )

        if self.use_rdkit:
            assert shared_features.rdkit_autoencoder is not None
            assert shared_features.rdkit_embedding_scaler is not None
            self.rdkit_autoencoder = shared_features.rdkit_autoencoder
            self.rdkit_autoencoder.eval()
            for parameter in self.rdkit_autoencoder.parameters():
                parameter.requires_grad_(False)
            self.register_buffer(
                "rdkit_embedding_mean",
                torch.as_tensor(shared_features.rdkit_embedding_scaler.mean_, dtype=torch.float32),
            )
            self.register_buffer(
                "rdkit_embedding_scale",
                torch.as_tensor(shared_features.rdkit_embedding_scaler.scale_, dtype=torch.float32),
            )
        else:
            self.rdkit_autoencoder = None

        if self.use_bob:
            assert shared_features.bob_autoencoder is not None
            assert shared_features.bob_embedding_scaler is not None
            self.bob_autoencoder = shared_features.bob_autoencoder
            self.bob_autoencoder.eval()
            for parameter in self.bob_autoencoder.parameters():
                parameter.requires_grad_(False)
            self.register_buffer(
                "bob_embedding_mean",
                torch.as_tensor(shared_features.bob_embedding_scaler.mean_, dtype=torch.float32),
            )
            self.register_buffer(
                "bob_embedding_scale",
                torch.as_tensor(shared_features.bob_embedding_scaler.scale_, dtype=torch.float32),
            )
        else:
            self.bob_autoencoder = None

    def _split_inputs(self, raw_inputs: Tuple[Tensor, ...]) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
        expected = 3 + int(self.use_rdkit) + int(self.use_bob)
        if len(raw_inputs) != expected:
            raise RuntimeError(f"The original-feature SHAP wrapper received {len(raw_inputs)} input groups, but {expected} groups are required.")
        cursor = 0
        node_x = raw_inputs[cursor]
        cursor += 1
        edge_attr = raw_inputs[cursor]
        cursor += 1
        graph_summary = raw_inputs[cursor]
        cursor += 1
        rdkit_x: Optional[Tensor] = None
        bob_x: Optional[Tensor] = None
        if self.use_rdkit:
            rdkit_x = raw_inputs[cursor]
            cursor += 1
        if self.use_bob:
            bob_x = raw_inputs[cursor]
            cursor += 1
        return node_x, edge_attr, graph_summary, rdkit_x, bob_x

    def _encode_graph_batch(self, node_x: Tensor, edge_attr: Tensor) -> Tensor:
        if node_x.ndim != 3 or edge_attr.ndim != 3:
            raise ValueError("Raw graph inputs for SHAP must be three-dimensional tensors with shape [batch, node/edge, feature].")
        if node_x.shape[0] != edge_attr.shape[0]:
            raise ValueError("The node and edge SHAP inputs have different batch sizes.")
        graph_embeddings: List[Tensor] = []
        for batch_id in range(node_x.shape[0]):
            node_z = self.graph_autoencoder.encode_nodes(
                node_x[batch_id], self.edge_index, edge_attr[batch_id]
            )
            graph_embeddings.append(node_z.mean(dim=0))
        return torch.stack(graph_embeddings, dim=0)

    def _build_modalities(self, raw_inputs: Tuple[Tensor, ...]) -> Dict[str, Tensor]:
        node_x, edge_attr, graph_summary, rdkit_x, bob_x = self._split_inputs(raw_inputs)
        graph_embedding = self._encode_graph_batch(node_x, edge_attr)
        graph_embedding = (graph_embedding - self.graph_embedding_mean) / self.graph_embedding_scale.clamp_min(1e-12)
        modalities: Dict[str, Tensor] = {
            "graph": torch.cat([graph_embedding, graph_summary], dim=1)
        }
        if self.use_rdkit:
            assert rdkit_x is not None and self.rdkit_autoencoder is not None
            rdkit_embedding = self.rdkit_autoencoder.encode(rdkit_x)
            rdkit_embedding = (rdkit_embedding - self.rdkit_embedding_mean) / self.rdkit_embedding_scale.clamp_min(1e-12)
            modalities["rdkit"] = rdkit_embedding
        if self.use_bob:
            assert bob_x is not None and self.bob_autoencoder is not None
            bob_embedding = self.bob_autoencoder.encode(bob_x)
            bob_embedding = (bob_embedding - self.bob_embedding_mean) / self.bob_embedding_scale.clamp_min(1e-12)
            modalities["bob"] = bob_embedding
        return modalities


class _RawOriginalClassificationProbabilityWrapper(_RawOriginalFeatureBase):

    def __init__(self, shared_features: SharedFeatureBundle, sample_id: str, classifier: RealFormerClassifier) -> None:
        super().__init__(shared_features, sample_id)
        self.classifier = classifier
        self.classifier.eval()
        for parameter in self.classifier.parameters():
            parameter.requires_grad_(False)

    def forward(self, *raw_inputs: Tensor) -> Tensor:
        logits, _ = self.classifier(self._build_modalities(raw_inputs))
        return F.softmax(logits, dim=1)


class _RawOriginalRegressionWrapper(_RawOriginalFeatureBase):

    def __init__(
        self,
        shared_features: SharedFeatureBundle,
        sample_id: str,
        regressor: ResNetRegressor,
        scaler_mean: float,
        scaler_scale: float,
    ) -> None:
        super().__init__(shared_features, sample_id)
        self.regressor = regressor
        self.regressor.eval()
        for parameter in self.regressor.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("target_scaler_mean", torch.tensor(float(scaler_mean), dtype=torch.float32))
        self.register_buffer("target_scaler_scale", torch.tensor(float(scaler_scale), dtype=torch.float32))

    def forward(self, *raw_inputs: Tensor) -> Tensor:
        modalities = self._build_modalities(raw_inputs)
        x_flat = torch.cat([modalities[name] for name in ("graph", "rdkit", "bob") if name in modalities], dim=1)
        return self.regressor(x_flat) * self.target_scaler_scale + self.target_scaler_mean


def _import_shap_module():
    try:
        import shap
    except ImportError as exc:
        raise ImportError("SHAP is not installed. Run: pip install shap matplotlib") from exc
    return shap


def _combine_train_validation_test_indices(
    split: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    train_idx = np.asarray(split["train"], dtype=int)
    val_idx = np.asarray(split["val"], dtype=int)
    test_idx = np.asarray(split["test"], dtype=int)
    all_indices = np.concatenate([train_idx, val_idx, test_idx]).astype(int)
    split_labels = np.asarray(
        ["Train"] * len(train_idx) + ["Validation"] * len(val_idx) + ["Test"] * len(test_idx),
        dtype=object,
    )
    if len(all_indices) != len(np.unique(all_indices)):
        raise RuntimeError("The train, validation, and test subsets contain duplicate samples, so combined SHAP results cannot be generated.")
    return all_indices, split_labels


def _feature_group_from_name(feature_name: str) -> str:
    return "Original feature"


def _save_shap_plots(
    shap_values: np.ndarray,
    feature_values: np.ndarray,
    feature_names: Sequence[str],
    output_prefix: Path,
    title_prefix: str,
) -> None:
    shap = _import_shap_module()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    max_display = min(int(SHAP_MAX_DISPLAY), len(feature_names))

    if SHAP_SAVE_BAR_PLOT:
        plt.figure(figsize=(10, max(5, 0.33 * max_display + 1.5)))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"The NumPy global RNG was seeded.*", category=FutureWarning)
            shap.summary_plot(
                shap_values,
                features=feature_values,
                feature_names=list(feature_names),
                plot_type="bar",
                max_display=max_display,
                show=False,
            )
        plt.title(f"{title_prefix}: mean |SHAP|")
        plt.tight_layout()
        plt.savefig(str(output_prefix) + "_bar.png", dpi=300, bbox_inches="tight")
        plt.close()

    if SHAP_SAVE_BEESWARM_PLOT:
        plt.figure(figsize=(10, max(5, 0.33 * max_display + 1.5)))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"The NumPy global RNG was seeded.*", category=FutureWarning)
            shap.summary_plot(
                shap_values,
                features=feature_values,
                feature_names=list(feature_names),
                max_display=max_display,
                show=False,
            )
        plt.title(f"{title_prefix}: original feature SHAP value distribution")
        plt.tight_layout()
        plt.savefig(str(output_prefix) + "_beeswarm.png", dpi=300, bbox_inches="tight")
        plt.close()


def _save_shap_common_tables(
    shap_values: np.ndarray,
    feature_values_display: np.ndarray,
    feature_names: Sequence[str],
    feature_groups: Sequence[str],
    base_table: pd.DataFrame,
    output_prefix: Path,
) -> None:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    if shap_values.shape[1] != len(feature_names) or len(feature_names) != len(feature_groups):
        raise RuntimeError("The dimensions of the SHAP values, original feature names, and feature groups are inconsistent.")
    shap_frame = pd.DataFrame(shap_values, columns=list(feature_names))
    values_frame = pd.DataFrame(
        feature_values_display,
        columns=[f"input__{name}" for name in feature_names],
    )
    sample_frame = pd.concat([base_table.reset_index(drop=True), shap_frame, values_frame], axis=1)
    sample_frame.to_csv(str(output_prefix) + "_sample_values.csv", index=False, encoding="utf-8-sig")

    importance = pd.DataFrame(
        {
            "feature": list(feature_names),
            "feature_group": list(feature_groups),
            "mean_abs_shap": np.mean(np.abs(shap_values), axis=0),
            "mean_shap": np.mean(shap_values, axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(str(output_prefix) + "_feature_importance.csv", index=False, encoding="utf-8-sig")
    (
        importance.groupby("feature_group", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
        .to_csv(str(output_prefix) + "_feature_group_importance.csv", index=False, encoding="utf-8-sig")
    )


def _training_baseline_vectors(
    shared_features: SharedFeatureBundle,
    train_idx: np.ndarray,
    ordered_sample_ids: Sequence[str],
) -> Dict[str, np.ndarray]:
    train_idx = np.asarray(train_idx, dtype=int)
    if len(train_idx) == 0:
        raise ValueError("The training subset for the current task is empty, so the original-feature SHAP baseline cannot be constructed.")
    train_ids = [ordered_sample_ids[int(i)] for i in train_idx]
    node_mean = np.concatenate(
        [shared_features.graph_items[sid].x.detach().cpu().numpy() for sid in train_ids], axis=0
    ).mean(axis=0).astype(np.float32)
    edge_mean = np.concatenate(
        [shared_features.graph_items[sid].edge_attr.detach().cpu().numpy() for sid in train_ids], axis=0
    ).mean(axis=0).astype(np.float32)
    baseline: Dict[str, np.ndarray] = {
        "node": node_mean,
        "edge": edge_mean,
        "graph_summary": shared_features.graph_summary_scaled[train_idx].mean(axis=0).astype(np.float32),
    }
    if shared_features.rdkit_scaled is not None:
        baseline["rdkit"] = shared_features.rdkit_scaled[train_idx].mean(axis=0).astype(np.float32)
    if shared_features.bob_scaled is not None:
        baseline["bob"] = shared_features.bob_scaled[train_idx].mean(axis=0).astype(np.float32)
    return baseline


def _raw_inputs_and_baseline_for_sample(
    shared_features: SharedFeatureBundle,
    sample_index: int,
    sample_id: str,
    baseline: Dict[str, np.ndarray],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    graph = shared_features.graph_items[sample_id]
    node_actual = graph.x.detach().cpu().numpy().astype(np.float32)[np.newaxis, :, :]
    edge_actual = graph.edge_attr.detach().cpu().numpy().astype(np.float32)[np.newaxis, :, :]
    node_background = np.broadcast_to(
        baseline["node"].reshape(1, 1, -1), node_actual.shape
    ).copy().astype(np.float32)
    edge_background = np.broadcast_to(
        baseline["edge"].reshape(1, 1, -1), edge_actual.shape
    ).copy().astype(np.float32)
    actual: List[np.ndarray] = [
        node_actual,
        edge_actual,
        shared_features.graph_summary_scaled[sample_index:sample_index + 1].astype(np.float32),
    ]
    background: List[np.ndarray] = [
        node_background,
        edge_background,
        baseline["graph_summary"].reshape(1, -1).astype(np.float32),
    ]
    if shared_features.rdkit_scaled is not None:
        actual.append(shared_features.rdkit_scaled[sample_index:sample_index + 1].astype(np.float32))
        background.append(baseline["rdkit"].reshape(1, -1).astype(np.float32))
    if shared_features.bob_scaled is not None:
        actual.append(shared_features.bob_scaled[sample_index:sample_index + 1].astype(np.float32))
        background.append(baseline["bob"].reshape(1, -1).astype(np.float32))
    return actual, background


def _normalise_multiinput_gradient_shap_values(
    raw_values: object,
    input_shapes: Sequence[Tuple[int, ...]],
    n_outputs: int,
) -> List[np.ndarray]:
    n_inputs = len(input_shapes)
    if n_inputs == 0:
        raise ValueError("input_shapes must not be empty.")
    if int(n_outputs) < 1:
        raise ValueError("n_outputs must be at least 1.")

    def _to_float_array(values: object, context: str) -> np.ndarray:
        if torch.is_tensor(values):
            return values.detach().cpu().numpy().astype(np.float32, copy=False)
        try:
            array = np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Could not convert {context} to a numerical SHAP array. This object is usually an output-major nested "
                f"SHAP return value and should first be separated by output and input group. Original error: {exc}"
            ) from exc
        if array.dtype == object:
            raise RuntimeError(f"{context} was converted to an object array, indicating an irregular nested structure.")
        return array

    def _normalise_one_input(array_like: object, expected_shape: Tuple[int, ...], input_index: int) -> np.ndarray:
        arr = _to_float_array(array_like, f"input group {input_index + 1}")
        expected_ndim_without_output = len(expected_shape)
        expected_with_output = tuple(expected_shape) + (int(n_outputs),)

        if arr.ndim == expected_ndim_without_output and tuple(arr.shape) == tuple(expected_shape):
            if n_outputs == 1:
                return arr[..., np.newaxis]
            raise RuntimeError(
                f"The SHAP array for input group {input_index + 1}, with shape {arr.shape}, is missing an output dimension; "
                f"the current model has {n_outputs} outputs."
            )

        if arr.ndim == expected_ndim_without_output + 1 and tuple(arr.shape) == expected_with_output:
            return arr

        if (
            arr.ndim == expected_ndim_without_output + 1
            and arr.shape[0] == int(n_outputs)
            and tuple(arr.shape[1:]) == tuple(expected_shape)
        ):
            return np.moveaxis(arr, 0, -1).astype(np.float32, copy=False)

        raise RuntimeError(
            f"The SHAP array for input group {input_index + 1} has an unexpected shape: {arr.shape}; "
            f"expected {expected_with_output} (output dimension last) or "
            f"{(int(n_outputs),) + tuple(expected_shape)} (output dimension first)."
        )

    if isinstance(raw_values, tuple):
        raw_values = list(raw_values)

    if isinstance(raw_values, np.ndarray) or torch.is_tensor(raw_values):
        if n_inputs != 1:
            raise RuntimeError(
                "GradientExplainer returned a single ndarray for a multi-input model, so the attribution of values to input groups cannot be determined."
            )
        return [_normalise_one_input(raw_values, input_shapes[0], 0)]

    if not isinstance(raw_values, list):
        raise RuntimeError(
            f"GradientExplainer returned an unexpected type: {type(raw_values).__name__}; "
            "expected ndarray, list[input], or list[output][input]."
        )

    if len(raw_values) == n_inputs:
        input_major_arrays: List[np.ndarray] = []
        input_major_ok = True
        for position, value in enumerate(raw_values):
            if isinstance(value, (list, tuple)) and not torch.is_tensor(value):
                input_major_ok = False
                break
            try:
                input_major_arrays.append(_normalise_one_input(value, input_shapes[position], position))
            except RuntimeError:
                input_major_ok = False
                break
        if input_major_ok and len(input_major_arrays) == n_inputs:
            return input_major_arrays

    if len(raw_values) == int(n_outputs) and all(isinstance(v, (list, tuple)) for v in raw_values):
        if not all(len(v) == n_inputs for v in raw_values):
            lengths = [len(v) if isinstance(v, (list, tuple)) else None for v in raw_values]
            raise RuntimeError(
                "An output-major nested SHAP structure was detected, but the number of input groups differs across outputs: "
                f"{lengths}; each output is expected to contain {n_inputs} input groups."
            )
        per_input: List[np.ndarray] = []
        for input_index, expected_shape in enumerate(input_shapes):
            output_slices: List[np.ndarray] = []
            for output_index in range(int(n_outputs)):
                one_output = _to_float_array(
                    raw_values[output_index][input_index],
                    f"output {output_index + 1}, input group {input_index + 1}",
                )
                if (
                    one_output.ndim == len(expected_shape) + 1
                    and tuple(one_output.shape[:-1]) == tuple(expected_shape)
                    and one_output.shape[-1] == 1
                ):
                    one_output = one_output[..., 0]
                if tuple(one_output.shape) != tuple(expected_shape):
                    raise RuntimeError(
                        f"In the output-major SHAP structure, output {output_index + 1}, input group {input_index + 1} "
                        f"has shape {one_output.shape}; expected {expected_shape}."
                    )
                output_slices.append(one_output)
            stacked = np.stack(output_slices, axis=-1).astype(np.float32, copy=False)
            per_input.append(_normalise_one_input(stacked, expected_shape, input_index))
        return per_input

    if int(n_outputs) == 1 and len(raw_values) == 1 and isinstance(raw_values[0], (list, tuple)):
        nested = raw_values[0]
        if len(nested) != n_inputs:
            raise RuntimeError(
                f"The single-output nested SHAP structure contains {len(nested)} input groups; expected {n_inputs}."
            )
        return [_normalise_one_input(value, input_shapes[i], i) for i, value in enumerate(nested)]

    nested_lengths = [len(v) if isinstance(v, (list, tuple)) else None for v in raw_values]
    raise RuntimeError(
        "The multi-input SHAP return structure from GradientExplainer could not be recognized. "
        f"raw_values outer length={len(raw_values)}, input groups={n_inputs}, outputs={n_outputs}, "
        f"nested lengths={nested_lengths}."
    )


def _aggregate_original_feature_shap_for_one_sample(
    shap_by_input: Sequence[np.ndarray],
    n_outputs: int,
    use_rdkit: bool,
    use_bob: bool,
) -> np.ndarray:
    expected = 3 + int(use_rdkit) + int(use_bob)
    if len(shap_by_input) != expected:
        raise RuntimeError("The number of original-feature SHAP input groups is inconsistent with the current input scenario.")
    node = shap_by_input[0][0].sum(axis=0)
    edge = shap_by_input[1][0].sum(axis=0)
    summary = shap_by_input[2][0]
    chunks: List[np.ndarray] = [summary, node, edge]
    cursor = 3
    if use_rdkit:
        chunks.append(shap_by_input[cursor][0])
        cursor += 1
    if use_bob:
        chunks.append(shap_by_input[cursor][0])
    result = np.concatenate(chunks, axis=0).astype(np.float32)
    if result.ndim != 2 or result.shape[1] != n_outputs:
        raise RuntimeError("The aggregated original-feature SHAP array has invalid dimensions.")
    return result


def _compute_raw_original_feature_gradient_shap(
    wrapper_factory,
    shared_features: SharedFeatureBundle,
    all_indices: np.ndarray,
    train_idx: np.ndarray,
    ordered_sample_ids: Sequence[str],
    n_outputs: int,
    task_label: str,
) -> Tuple[np.ndarray, float]:
    shap = _import_shap_module()
    device = torch.device(DEVICE)
    baseline = _training_baseline_vectors(shared_features, train_idx, ordered_sample_ids)
    n_features = len(shared_features.raw_shap_feature_names)
    all_shap = np.zeros((len(all_indices), n_features, n_outputs), dtype=np.float32)
    max_wrapper_consistency_error = 0.0

    for position, sample_index in enumerate(all_indices):
        sample_index = int(sample_index)
        sample_id = ordered_sample_ids[sample_index]
        wrapper, expected_flat_output = wrapper_factory(sample_index, sample_id)
        wrapper = wrapper.to(device)
        wrapper.eval()
        actual_np, background_np = _raw_inputs_and_baseline_for_sample(
            shared_features, sample_index, sample_id, baseline
        )
        actual_tensors = [torch.as_tensor(value, dtype=torch.float32, device=device) for value in actual_np]
        background_tensors = [torch.as_tensor(value, dtype=torch.float32, device=device) for value in background_np]
        with torch.no_grad():
            wrapper_prediction = wrapper(*actual_tensors).detach().cpu().numpy().reshape(-1)
        expected_flat_output = np.asarray(expected_flat_output, dtype=np.float32).reshape(-1)
        max_wrapper_consistency_error = max(
            max_wrapper_consistency_error,
            float(np.max(np.abs(wrapper_prediction - expected_flat_output))),
        )
        explainer = shap.GradientExplainer(wrapper, background_tensors)
        raw_values = explainer.shap_values(actual_tensors, nsamples=int(SHAP_GRADIENT_NSAMPLES))
        shap_by_input = _normalise_multiinput_gradient_shap_values(
            raw_values=raw_values,
            input_shapes=[tuple(value.shape) for value in actual_np],
            n_outputs=n_outputs,
        )
        aggregate = _aggregate_original_feature_shap_for_one_sample(
            shap_by_input=shap_by_input,
            n_outputs=n_outputs,
            use_rdkit=shared_features.rdkit_scaled is not None,
            use_bob=shared_features.bob_scaled is not None,
        )
        if aggregate.shape[0] != n_features:
            raise RuntimeError("The number of aggregated original-feature SHAP values does not match the number of original feature names.")
        all_shap[position] = aggregate
    return all_shap, max_wrapper_consistency_error


def generate_classification_shap_results(
    classification_result: Dict[str, object],
    shared_features: SharedFeatureBundle,
    y_class: np.ndarray,
    ordered_sample_ids: Sequence[str],
    metadata: pd.DataFrame,
) -> Path:
    split_seed = int(classification_result["selected_seed"])
    split: Dict[str, np.ndarray] = classification_result["split"]
    model: RealFormerClassifier = classification_result["model"]
    probabilities_all = np.asarray(classification_result["probabilities_all"], dtype=np.float32)

    task_dir = SHAP_OUTPUT_DIR / f"classification_fixed_split_seed_{split_seed}"
    task_dir.mkdir(parents=True, exist_ok=True)
    _save_task_split_assignment(task_dir, split, ordered_sample_ids, metadata)
    all_indices, dataset_split_labels = _combine_train_validation_test_indices(split)

    def wrapper_factory(sample_index: int, sample_id: str):
        wrapper = _RawOriginalClassificationProbabilityWrapper(shared_features, sample_id, model)
        return wrapper, probabilities_all[sample_index]

    raw_shap, consistency_error = _compute_raw_original_feature_gradient_shap(
        wrapper_factory=wrapper_factory,
        shared_features=shared_features,
        all_indices=all_indices,
        train_idx=split["train"],
        ordered_sample_ids=ordered_sample_ids,
        n_outputs=5,
        task_label="Classification",
    )
    pred_class_model = probabilities_all[all_indices].argmax(axis=1).astype(int)
    selected_shap = np.stack(
        [raw_shap[row_i, :, class_i] for row_i, class_i in enumerate(pred_class_model)], axis=0
    ).astype(np.float32)
    feature_display_values = shared_features.raw_shap_display_values[all_indices]

    pd.DataFrame(
        {
            "background_source": ["training-subset mean baseline; graph topology fixed per explained molecule"],
            "background_n": [len(split["train"])],
            "explained_samples": ["combined_train_validation_test"],
            "explained_n": [len(all_indices)],
            "gradient_nsamples": [int(SHAP_GRADIENT_NSAMPLES)],
            "explained_output": ["predicted class probability for each sample"],
            "feature_space": ["original graph summary/node/edge features + original RDKit/BoB descriptors"],
            "graph_aggregation": ["sum SHAP across atoms/edges; plot input values are within-molecule means"],
            "max_end_to_end_wrapper_probability_error": [consistency_error],
        }
    ).to_csv(task_dir / "shap_protocol.csv", index=False, encoding="utf-8-sig")

    base_table = pd.DataFrame(
        {
            "Sample_ID": [ordered_sample_ids[i] for i in all_indices],
            "SMILES": metadata.iloc[all_indices]["SMILES"].to_numpy(),
            "Abberivations": metadata.iloc[all_indices]["Abberivations"].to_numpy(),
            "Dataset_Split": dataset_split_labels,
            "true_class_model_0_to_4": y_class[all_indices],
            "true_class_original_1_to_5": y_class[all_indices] + 1,
            "predicted_class_model_0_to_4": pred_class_model,
            "predicted_class_original_1_to_5": pred_class_model + 1,
            "predicted_class_probability": probabilities_all[all_indices, pred_class_model],
        }
    )
    output_prefix = task_dir / "classification_original_feature_shap_combined_train_validation_test_predicted_class"
    _save_shap_common_tables(
        shap_values=selected_shap,
        feature_values_display=feature_display_values,
        feature_names=shared_features.raw_shap_feature_names,
        feature_groups=shared_features.raw_shap_feature_groups,
        base_table=base_table,
        output_prefix=output_prefix,
    )
    _save_shap_plots(
        shap_values=selected_shap,
        feature_values=feature_display_values,
        feature_names=shared_features.raw_shap_feature_names,
        output_prefix=output_prefix,
        title_prefix="Classification combined train + validation + test (predicted class probability)",
    )

    classwise = pd.DataFrame(
        {
            "feature": shared_features.raw_shap_feature_names,
            "feature_group": shared_features.raw_shap_feature_groups,
        }
    )
    for class_id in range(5):
        classwise[f"class_{class_id + 1}_mean_abs_shap"] = np.mean(
            np.abs(raw_shap[:, :, class_id]), axis=0
        )
    classwise.to_csv(
        task_dir / "classification_original_feature_shap_combined_train_validation_test_classwise_mean_abs.csv",
        index=False,
        encoding="utf-8-sig",
    )
    np.savez_compressed(
        task_dir / "classification_original_feature_shap_combined_train_validation_test_all_class_outputs.npz",
        shap_values=raw_shap,
        sample_indices=all_indices,
        dataset_split=dataset_split_labels,
        predicted_class_model_0_to_4=pred_class_model,
        class_probabilities=probabilities_all[all_indices],
        feature_names=np.asarray(shared_features.raw_shap_feature_names, dtype=object),
        feature_groups=np.asarray(shared_features.raw_shap_feature_groups, dtype=object),
    )
    return task_dir


def generate_regression_shap_results(
    regression_result: Dict[str, object],
    shared_features: SharedFeatureBundle,
    y_target: np.ndarray,
    ordered_sample_ids: Sequence[str],
    metadata: pd.DataFrame,
) -> Path:
    target_name = str(regression_result["target"])
    split_seed = int(regression_result["selected_seed"])
    split: Dict[str, np.ndarray] = regression_result["split"]
    model: ResNetRegressor = regression_result["model"]
    prediction_all = np.asarray(regression_result["prediction_all"], dtype=np.float32)
    model_info: dict = regression_result["model_info"]

    if "target_scaler_mean" not in model_info or "target_scaler_scale" not in model_info:
        raise RuntimeError("The regression model metadata lacks target-scaling parameters, so SHAP values cannot be computed in the original target units.")

    target_safe = safe_filename_component(target_name)
    task_dir = SHAP_OUTPUT_DIR / f"regression_{target_safe}_fixed_split_seed_{split_seed}"
    task_dir.mkdir(parents=True, exist_ok=True)
    _save_task_split_assignment(task_dir, split, ordered_sample_ids, metadata)
    all_indices, dataset_split_labels = _combine_train_validation_test_indices(split)

    def wrapper_factory(sample_index: int, sample_id: str):
        wrapper = _RawOriginalRegressionWrapper(
            shared_features=shared_features,
            sample_id=sample_id,
            regressor=model,
            scaler_mean=float(model_info["target_scaler_mean"]),
            scaler_scale=float(model_info["target_scaler_scale"]),
        )
        return wrapper, np.asarray([prediction_all[sample_index]], dtype=np.float32)

    raw_shap, consistency_error = _compute_raw_original_feature_gradient_shap(
        wrapper_factory=wrapper_factory,
        shared_features=shared_features,
        all_indices=all_indices,
        train_idx=split["train"],
        ordered_sample_ids=ordered_sample_ids,
        n_outputs=1,
        task_label=f"Regression {target_name}",
    )
    shap_values = raw_shap[:, :, 0].astype(np.float32)
    feature_display_values = shared_features.raw_shap_display_values[all_indices]

    pd.DataFrame(
        {
            "target": [target_name],
            "background_source": ["training-subset mean baseline; graph topology fixed per explained molecule"],
            "background_n": [len(split["train"])],
            "explained_samples": ["combined_train_validation_test"],
            "explained_n": [len(all_indices)],
            "gradient_nsamples": [int(SHAP_GRADIENT_NSAMPLES)],
            "explained_output": ["raw-unit regression prediction"],
            "feature_space": ["original graph summary/node/edge features + original RDKit/BoB descriptors"],
            "graph_aggregation": ["sum SHAP across atoms/edges; plot input values are within-molecule means"],
            "max_end_to_end_wrapper_prediction_error": [consistency_error],
        }
    ).to_csv(task_dir / "shap_protocol.csv", index=False, encoding="utf-8-sig")

    base_table = pd.DataFrame(
        {
            "Sample_ID": [ordered_sample_ids[i] for i in all_indices],
            "SMILES": metadata.iloc[all_indices]["SMILES"].to_numpy(),
            "Abberivations": metadata.iloc[all_indices]["Abberivations"].to_numpy(),
            "Dataset_Split": dataset_split_labels,
            "target": target_name,
            "observed_target": y_target[all_indices],
            "predicted_target": prediction_all[all_indices],
        }
    )
    output_prefix = task_dir / "regression_original_feature_shap_combined_train_validation_test"
    _save_shap_common_tables(
        shap_values=shap_values,
        feature_values_display=feature_display_values,
        feature_names=shared_features.raw_shap_feature_names,
        feature_groups=shared_features.raw_shap_feature_groups,
        base_table=base_table,
        output_prefix=output_prefix,
    )
    _save_shap_plots(
        shap_values=shap_values,
        feature_values=feature_display_values,
        feature_names=shared_features.raw_shap_feature_names,
        output_prefix=output_prefix,
        title_prefix=f"Regression {target_name} | combined train + validation + test",
    )
    np.savez_compressed(
        task_dir / "regression_original_feature_shap_combined_train_validation_test_raw_values.npz",
        shap_values=raw_shap,
        sample_indices=all_indices,
        dataset_split=dataset_split_labels,
        feature_names=np.asarray(shared_features.raw_shap_feature_names, dtype=object),
        feature_groups=np.asarray(shared_features.raw_shap_feature_groups, dtype=object),
    )
    return task_dir


def format_classification_test_metrics(
    scenario_name: str,
    selected_seed: int,
    split: Dict[str, np.ndarray],
    test_metrics: Dict[str, float],
) -> str:
    lines = [
        "=" * 100,
        "[Final test-set classification result]",
        f"Input scenario: {INPUT_SCENARIO} ({scenario_name})",
        f"Selected task-specific split seed: {selected_seed}",
        "Supervised split (train / validation / test): "
        f"{len(split['train'])} / {len(split['val'])} / {len(split['test'])}",
        "",
        "metric\tvalue",
    ]
    lines.extend([f"{key}\t{_format_float(value)}" for key, value in test_metrics.items()])
    lines.append("")
    return "\n".join(lines)


def format_regression_target_test_metrics(
    scenario_name: str,
    target_name: str,
    selected_seed: int,
    split: Dict[str, np.ndarray],
    test_metrics: Dict[str, float],
) -> str:
    lines = [
        "=" * 100,
        "[Final test-set independently trained single-target regression result]",
        f"Input scenario: {INPUT_SCENARIO} ({scenario_name})",
        f"Target: {target_name}",
        f"Selected task-specific split seed: {selected_seed}",
        "Supervised split (train / validation / test): "
        f"{len(split['train'])} / {len(split['val'])} / {len(split['test'])}",
        "",
        "target\tn_test_observed\tMAE\tRMSE\tR2",
        f"{target_name}\t{int(test_metrics['n_test_observed'])}\t"
        f"{_format_float(test_metrics['MAE'])}\t{_format_float(test_metrics['RMSE'])}\t"
        f"{_format_float(test_metrics['R2'])}",
        "",
    ]
    return "\n".join(lines)



@dataclass
class ProjectData:
    scenario_name: str
    tables: dict
    ordered_sample_ids: List[str]
    metadata: pd.DataFrame
    y_class: np.ndarray
    y_reg: np.ndarray
    use_graph: bool
    use_rdkit: bool
    use_bob: bool


def validate_runtime_configuration() -> None:
    if PRINT_TRAINING_LOSS_EVERY_N_EPOCHS < 0:
        raise ValueError("PRINT_TRAINING_LOSS_EVERY_N_EPOCHS must be greater than or equal to 0.")
    if SHAP_BACKGROUND_MAX_SAMPLES < 1:
        raise ValueError("SHAP_BACKGROUND_MAX_SAMPLES must be at least 1.")
    if SHAP_GRADIENT_NSAMPLES < 1:
        raise ValueError("SHAP_GRADIENT_NSAMPLES must be at least 1.")
    if SHAP_PROGRESS_EVERY_N_SAMPLES < 0:
        raise ValueError("SHAP_PROGRESS_EVERY_N_SAMPLES must be greater than or equal to 0.")
    if not USE_ALL_RAW_SAMPLES_FOR_UNSUPERVISED_PRETRAINING:
        raise ValueError(
            "The split implementation requires the shared unsupervised features to be constructed only once. Keep "
            "USE_ALL_RAW_SAMPLES_FOR_UNSUPERVISED_PRETRAINING = True."
        )


def load_project_data() -> ProjectData:
    """Read and align all input tables without training any supervised model."""
    validate_runtime_configuration()
    use_graph, use_rdkit, use_bob, scenario_name = parse_scenario(INPUT_SCENARIO)
    tables = load_input_tables(DATA_DIR)
    _require_fixed_regression_seeds(tables["regression_cols"])
    ordered_sample_ids, metadata = validate_and_align_smiles(tables)
    y_class = metadata["class_label_model_0_to_4"].to_numpy(dtype=np.int64)
    y_reg = metadata[[f"reg__{c}" for c in tables["regression_cols"]]].to_numpy(dtype=np.float32)
    return ProjectData(
        scenario_name=scenario_name,
        tables=tables,
        ordered_sample_ids=list(ordered_sample_ids),
        metadata=metadata,
        y_class=y_class,
        y_reg=y_reg,
        use_graph=use_graph,
        use_rdkit=use_rdkit,
        use_bob=use_bob,
    )


def _move_shared_feature_models_to_cpu(bundle: SharedFeatureBundle) -> SharedFeatureBundle:
    bundle.graph_autoencoder = bundle.graph_autoencoder.to("cpu")
    bundle.graph_autoencoder.eval()
    if bundle.rdkit_autoencoder is not None:
        bundle.rdkit_autoencoder = bundle.rdkit_autoencoder.to("cpu")
        bundle.rdkit_autoencoder.eval()
    if bundle.bob_autoencoder is not None:
        bundle.bob_autoencoder = bundle.bob_autoencoder.to("cpu")
        bundle.bob_autoencoder.eval()
    return bundle


def save_shared_feature_bundle(
    bundle: SharedFeatureBundle,
    ordered_sample_ids: Sequence[str],
    path: Path = SHARED_FEATURE_BUNDLE_PATH,
) -> Path:
    """Save the one-time unsupervised representations and encoders required for SHAP."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = _move_shared_feature_models_to_cpu(bundle)
    payload = {
        "input_scenario": int(INPUT_SCENARIO),
        "ordered_sample_ids": list(ordered_sample_ids),
        "flat_feature_names": list(bundle.flat_feature_names),
        "bundle": bundle,
    }
    joblib.dump(payload, path, compress=3)
    return path


def load_shared_feature_bundle(
    ordered_sample_ids: Sequence[str],
    path: Path = SHARED_FEATURE_BUNDLE_PATH,
) -> SharedFeatureBundle:
    if not path.exists():
        raise FileNotFoundError(
            f"Shared feature cache not found: {path}. Run Task3_Risk_subtype_classification.py "
            "or Task4_Multi_module_risk_prediction.py first."
        )
    payload = joblib.load(path)
    if int(payload.get("input_scenario", -1)) != int(INPUT_SCENARIO):
        raise ValueError("The INPUT_SCENARIO stored in the shared feature cache does not match the current configuration.")
    cached_ids = list(payload.get("ordered_sample_ids", []))
    if cached_ids != list(ordered_sample_ids):
        raise ValueError(
            "The sample order in the shared feature cache does not match the current input data. Delete the cache and rerun the classification or regression task."
        )
    bundle = payload.get("bundle")
    if not isinstance(bundle, SharedFeatureBundle):
        raise TypeError("The shared feature cache has an invalid format.")
    return _move_shared_feature_models_to_cpu(bundle)


def get_or_create_shared_feature_bundle(
    project_data: ProjectData,
    force_rebuild: bool = False,
) -> SharedFeatureBundle:
    if SHARED_FEATURE_BUNDLE_PATH.exists() and not force_rebuild:
        return load_shared_feature_bundle(project_data.ordered_sample_ids)
    bundle = prepare_shared_unsupervised_features(
        tables=project_data.tables,
        ordered_sample_ids=project_data.ordered_sample_ids,
        metadata=project_data.metadata,
        use_graph=project_data.use_graph,
        use_rdkit=project_data.use_rdkit,
        use_bob=project_data.use_bob,
    )
    save_shared_feature_bundle(bundle, project_data.ordered_sample_ids)
    return bundle


def _cpu_state_dict(model: nn.Module) -> Dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def _torch_load_checkpoint(path: Path) -> dict:
    # PyTorch 2.6+ defaults to weights_only=True; older versions do not accept the argument.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_classification_artifact(
    result: Dict[str, object],
    shared_features: SharedFeatureBundle,
    path: Path = CLASSIFICATION_ARTIFACT_PATH,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    model: RealFormerClassifier = result["model"]
    checkpoint = {
        "input_scenario": int(INPUT_SCENARIO),
        "state_dict": _cpu_state_dict(model),
        "modality_dims": {name: int(values.shape[1]) for name, values in shared_features.modalities.items()},
        "n_classes": 5,
        "selected_seed": int(result["selected_seed"]),
        "split": {key: np.asarray(value, dtype=int) for key, value in result["split"].items()},
        "test_metrics": dict(result["test_metrics"]),
        "probabilities_all": np.asarray(result["probabilities_all"], dtype=np.float32),
        "cls_embeddings_all": np.asarray(result["cls_embeddings_all"], dtype=np.float32),
        "model_info": dict(result["model_info"]),
        "task_dir": str(result["task_dir"]),
    }
    torch.save(checkpoint, path)
    return path


def load_classification_artifact(
    shared_features: SharedFeatureBundle,
    path: Path = CLASSIFICATION_ARTIFACT_PATH,
) -> Dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(
            f"Classification model not found: {path}. Run Task3_Risk_subtype_classification.py first."
        )
    checkpoint = _torch_load_checkpoint(path)
    if int(checkpoint.get("input_scenario", -1)) != int(INPUT_SCENARIO):
        raise ValueError("The INPUT_SCENARIO stored in the classification model does not match the current configuration.")
    expected_dims = {name: int(values.shape[1]) for name, values in shared_features.modalities.items()}
    saved_dims = {str(k): int(v) for k, v in checkpoint["modality_dims"].items()}
    if saved_dims != expected_dims:
        raise ValueError("The input-modality dimensions of the classification model do not match the shared feature cache.")
    encoder_cls = import_realformer_encoder(REALFORMER_DIR)
    model = RealFormerClassifier(saved_dims, int(checkpoint["n_classes"]), encoder_cls)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(torch.device(DEVICE)).eval()
    return {
        "selected_seed": int(checkpoint["selected_seed"]),
        "split": {key: np.asarray(value, dtype=int) for key, value in checkpoint["split"].items()},
        "test_metrics": dict(checkpoint["test_metrics"]),
        "probabilities_all": np.asarray(checkpoint["probabilities_all"], dtype=np.float32),
        "cls_embeddings_all": np.asarray(checkpoint["cls_embeddings_all"], dtype=np.float32),
        "model_info": dict(checkpoint["model_info"]),
        "model": model,
        "task_dir": Path(checkpoint["task_dir"]),
    }


def regression_artifact_path(target_name: str) -> Path:
    return REGRESSION_ARTIFACT_DIR / f"{safe_filename_component(target_name)}.pt"


def save_regression_artifact(
    result: Dict[str, object],
    input_dim: int,
) -> Path:
    target_name = str(result["target"])
    path = regression_artifact_path(target_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    model: ResNetRegressor = result["model"]
    checkpoint = {
        "input_scenario": int(INPUT_SCENARIO),
        "state_dict": _cpu_state_dict(model),
        "input_dim": int(input_dim),
        "hidden_dim": int(model.input_layer[0].out_features),
        "n_blocks": int(len(model.blocks)),
        "output_dim": int(model.output_layer[-1].out_features),
        "dropout": float(model.output_layer[1].p),
        "target": target_name,
        "target_index": int(result["target_index"]),
        "selected_seed": int(result["selected_seed"]),
        "split": {key: np.asarray(value, dtype=int) for key, value in result["split"].items()},
        "test_metrics": dict(result["test_metrics"]),
        "prediction_all": np.asarray(result["prediction_all"], dtype=np.float32),
        "model_info": dict(result["model_info"]),
        "task_dir": str(result["task_dir"]),
    }
    torch.save(checkpoint, path)
    return path


def load_regression_artifact(
    target_name: str,
    expected_input_dim: int,
) -> Dict[str, object]:
    path = regression_artifact_path(target_name)
    if not path.exists():
        raise FileNotFoundError(
            f"Regression model not found: {path}. Run Task4_Multi_module_risk_prediction.py first."
        )
    checkpoint = _torch_load_checkpoint(path)
    if int(checkpoint.get("input_scenario", -1)) != int(INPUT_SCENARIO):
        raise ValueError(f"The INPUT_SCENARIO stored in regression model '{target_name}' does not match the current configuration.")
    if int(checkpoint["input_dim"]) != int(expected_input_dim):
        raise ValueError(f"The input dimension of regression model '{target_name}' does not match the shared feature cache.")
    model = ResNetRegressor(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
        n_blocks=int(checkpoint["n_blocks"]),
        output_dim=int(checkpoint["output_dim"]),
        dropout=float(checkpoint["dropout"]),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(torch.device(DEVICE)).eval()
    return {
        "target": str(checkpoint["target"]),
        "target_index": int(checkpoint["target_index"]),
        "selected_seed": int(checkpoint["selected_seed"]),
        "split": {key: np.asarray(value, dtype=int) for key, value in checkpoint["split"].items()},
        "test_metrics": dict(checkpoint["test_metrics"]),
        "prediction_all": np.asarray(checkpoint["prediction_all"], dtype=np.float32),
        "model_info": dict(checkpoint["model_info"]),
        "model": model,
        "task_dir": Path(checkpoint["task_dir"]),
    }


def save_regression_manifest(target_names: Sequence[str]) -> Path:
    REGRESSION_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_json(
        {
            "input_scenario": int(INPUT_SCENARIO),
            "targets": [str(name) for name in target_names],
            "artifact_files": [str(regression_artifact_path(str(name))) for name in target_names],
        },
        REGRESSION_MANIFEST_PATH,
    )
    return REGRESSION_MANIFEST_PATH
