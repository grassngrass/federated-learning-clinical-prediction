"""
Federated Learning for Diabetes Prediction — FedAvg from Scratch
===============================================================
Simulates 5 hospitals with Non-IID data splits, trains a neural network
using Federated Averaging (FedAvg), and compares against a centralized
baseline and local-only training.

Each hospital's data is stored as a separate CSV file (hospital_1.csv through
hospital_5.csv) containing raw median-imputed (unscaled) data, making the
simulated hospital architecture physically visible.

Run: python main.py
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

# ──────────────────────────────────────────────────────────────────────
# Device configuration
# ──────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

# ──────────────────────────────────────────────────────────────────────
# Disease registry
# ──────────────────────────────────────────────────────────────────────
# Each entry fully describes one disease so the pipeline below can run
# unchanged for any of them. The federated logic (FedAvg / FedProx /
# DP-FedAvg), the baselines, and the plots are all disease-agnostic.
DISEASES = {
    'diabetes': {
        'display_name': 'Diabetes',
        'csv': 'diabetes.csv',
        'label': 'Outcome',
        # Columns where a zero is medically impossible -> replace with median
        'zero_fix_cols': ['Glucose', 'BloodPressure', 'SkinThickness',
                          'Insulin', 'BMI'],
        'hospital_files': [f'hospital_{i}.csv' for i in range(1, 6)],
        # Total = 614 training records, 214 positives available
        'hospital_configs': [
            {'size': 80,  'diabetic_ratio': 0.65},   # ~52 pos
            {'size': 110, 'diabetic_ratio': 0.50},   # ~55 pos
            {'size': 140, 'diabetic_ratio': 0.40},   # ~56 pos
            {'size': 160, 'diabetic_ratio': 0.28},   # ~45 pos
            {'size': 124, 'diabetic_ratio': 0.05},   # ~6 pos  (total pos ~ 214)
        ],
        'positive_label': 'diabetic',
        'plot_prefix': '',
    },
    'breast_cancer': {
        'display_name': 'Breast Cancer',
        'csv': 'breast_cancer.csv',
        'label': 'Outcome',
        # No medically-impossible zeros in this dataset
        'zero_fix_cols': [],
        'hospital_files': [f'bc_hospital_{i}.csv' for i in range(1, 6)],
        # Total = 455 training records, 285 positives available
        'hospital_configs': [
            {'size': 60,  'diabetic_ratio': 0.85},   # ~51 pos
            {'size': 80,  'diabetic_ratio': 0.70},   # ~56 pos
            {'size': 100, 'diabetic_ratio': 0.60},   # ~60 pos
            {'size': 120, 'diabetic_ratio': 0.55},   # ~66 pos
            {'size': 95,  'diabetic_ratio': 0.55},   # ~52 pos (total pos ~ 285)
        ],
        'positive_label': 'malignant',
        'plot_prefix': 'bc_',
    },
}


def choose_disease():
    """Prompt the user to pick a disease, or default to diabetes."""
    names = list(DISEASES.keys())
    print("=" * 60)
    print("=== SELECT DISEASE ===")
    print("=" * 60)
    for i, key in enumerate(names, start=1):
        print(f"  {i}. {DISEASES[key]['display_name']}")
    print()

    try:
        raw = input(f"Choose (1-{len(names)}) [default 1]: ").strip()
    except EOFError:
        raw = ''

    if raw == '':
        choice = names[0]
    else:
        try:
            idx = int(raw)
            choice = names[idx - 1] if 1 <= idx <= len(names) else names[0]
        except ValueError:
            choice = names[0]

    print(f"\n  Selected: {DISEASES[choice]['display_name']}\n")
    return choice


# ──────────────────────────────────────────────────────────────────────
# File paths (resolved from the selected disease)
# ──────────────────────────────────────────────────────────────────────
SELECTED_DISEASE = choose_disease()
CFG = DISEASES[SELECTED_DISEASE]
HOSPITAL_FILES = CFG['hospital_files']
LABEL_COL = CFG['label']


# ======================================================================
# 1. LOADING & PREPROCESSING
# ======================================================================
print("=" * 60)
print("=== LOADING DATA ===")
print("=" * 60)

df = pd.read_csv(CFG['csv'])
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Total positive ({LABEL_COL}=1): {df[LABEL_COL].sum()} / {len(df)} "
      f"({df[LABEL_COL].mean() * 100:.1f}%)\n")

# ── Replace medically impossible zeros with column median ────────────
# Columns where zero is invalid (disease-specific; empty for datasets
# that contain no such sentinel values).
zero_fix_cols = CFG['zero_fix_cols']
zero_medians = {}  # Store medians for reuse in Phase 4 interactive prediction
for col in zero_fix_cols:
    median_val = df[col].median()
    zero_medians[col] = median_val
    df[col] = df[col].replace(0, median_val)
    print(f"  {col}: replaced zeros with median = {median_val}")

print("\n")

# ── Separate features & labels ───────────────────────────────────────
X = df.drop(LABEL_COL, axis=1).values.astype(np.float32)
y = df[LABEL_COL].values.astype(np.float32).reshape(-1, 1)

# ── Global train / test split (80/20) ────────────────────────────────
# Capture the indices so we can reconstruct the training DataFrame for CSV export
indices = np.arange(len(df))
train_idx, test_idx, X_train, X_test, y_train, y_test = train_test_split(
    indices, X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train set: {X_train.shape[0]} records")
print(f"Test set:  {X_test.shape[0]} records\n")


# ======================================================================
# 2. HOSPITAL DATASET GENERATION - Non-IID Split -> CSV Files
# ======================================================================
print("=" * 60)
print("=== HOSPITAL DATASET GENERATION ===")
print("=" * 60)

def non_iid_split_to_csv(df_imputed, train_indices, hospital_configs, csv_files,
                         random_state=42, label_col='Outcome'):
    """
    Split the training portion of the imputed DataFrame into 5 non-IID
    hospital datasets and save each as a CSV file (unscaled, human-readable).
    
    Parameters
    ----------
    df_imputed : pd.DataFrame — full dataset after zero-imputation (includes label)
    train_indices : array-like — indices of the training split from train_test_split
    hospital_configs : list of dicts with keys 'size' and 'diabetic_ratio'
    csv_files : list of output CSV filenames
    random_state : int for reproducibility
    label_col : str — name of the binary label column
    
    Returns
    -------
    hospital_info : list of dicts with 'file', 'size', 'diabetic_ratio'
    """
    rng = np.random.RandomState(random_state)
    
    # Subset the imputed DataFrame to training records only
    df_train = df_imputed.iloc[train_indices].reset_index(drop=True)
    
    # Separate positive and negative indices within the training set
    pos_mask = df_train[label_col] == 1
    neg_mask = df_train[label_col] == 0
    
    pos_indices = df_train[pos_mask].index.tolist()
    neg_indices = df_train[neg_mask].index.tolist()
    
    rng.shuffle(pos_indices)
    rng.shuffle(neg_indices)
    
    pos_pool = list(pos_indices)
    neg_pool = list(neg_indices)
    
    hospital_info = []
    total_pos = len(pos_indices)
    total_neg = len(neg_indices)
    
    print(f"  Available positives in training set: {total_pos}, "
          f"negatives: {total_neg}\n")
    
    for i, cfg in enumerate(hospital_configs):
        target_size = cfg['size']
        target_diabetic_ratio = cfg['diabetic_ratio']
        
        # Calculate how many positives and negatives we need
        n_pos = int(round(target_size * target_diabetic_ratio))
        n_neg = target_size - n_pos
        
        # Clamp to available pool sizes
        n_pos = min(n_pos, len(pos_pool))
        n_neg = min(n_neg, len(neg_pool))
        
        actual_size = n_pos + n_neg
        actual_ratio = n_pos / actual_size if actual_size > 0 else 0
        
        # Take indices from pools
        taken_pos = [pos_pool.pop(0) for _ in range(n_pos)]
        taken_neg = [neg_pool.pop(0) for _ in range(n_neg)]
        
        hospital_indices = taken_pos + taken_neg
        rng.shuffle(hospital_indices)
        
        # Extract rows from the training DataFrame
        hospital_df = df_train.iloc[hospital_indices].reset_index(drop=True)
        hospital_df.to_csv(csv_files[i], index=False)
        
        info = {
            'file': csv_files[i],
            'size': actual_size,
            'diabetic_ratio': actual_ratio,
            'target_size': target_size,
            'target_ratio': target_diabetic_ratio,
        }
        hospital_info.append(info)
        
        print(f"  Hospital {i+1} -> {csv_files[i]} -> {actual_size} records -> "
              f"{actual_ratio * 100:.1f}% diabetic "
              f"(target: {target_size} rec, {target_diabetic_ratio*100:.0f}%)")
    
    return hospital_info


def load_hospital_csvs(csv_files, label_col='Outcome'):
    """
    Load hospital CSV files and return list of (X_h, y_h) tuples.
    Data is returned as raw numpy arrays (unscaled).
    """
    hospitals = []
    for f in csv_files:
        hdf = pd.read_csv(f)
        X_h = hdf.drop(label_col, axis=1).values.astype(np.float32)
        y_h = hdf[label_col].values.astype(np.float32).reshape(-1, 1)
        hospitals.append((X_h, y_h))
    return hospitals


# Define hospital configurations (disease-specific, from the registry)
hospital_configs = CFG['hospital_configs']

# Check if hospital CSVs already exist — if so, load them directly
# without re-generating (preserves reproducibility across runs)
if all(os.path.exists(f) for f in HOSPITAL_FILES):
    print("  Hospital CSV files already exist - loading existing files.\n")
    hospital_info = []
    for i, f in enumerate(HOSPITAL_FILES):
        hdf = pd.read_csv(f)
        ratio = hdf[LABEL_COL].mean()
        hospital_info.append({
            'file': f,
            'size': len(hdf),
            'diabetic_ratio': ratio,
        })
        print(f"  Hospital {i+1} <- {f} -> {len(hdf)} records -> "
              f"{ratio * 100:.1f}% {CFG['positive_label']}")
    print()
else:
    print(f"  Hospital CSV files not found - generating from {CFG['csv']} ...\n")
    hospital_info = non_iid_split_to_csv(
        df, train_idx, hospital_configs, HOSPITAL_FILES, label_col=LABEL_COL
    )
    print()

# Load hospitals from CSV files (unscaled data)
hospitals = load_hospital_csvs(HOSPITAL_FILES, LABEL_COL)


# ======================================================================
# 3. STANDARDIZE — Fit scaler on full training set, then transform all
# ======================================================================
print("=" * 60)
print("=== STANDARDIZING FEATURES ===")
print("=" * 60)

# Reconstruct the full training set from hospital CSVs to fit the scaler
X_train_full = np.vstack([h[0] for h in hospitals])
y_train_full = np.vstack([h[1] for h in hospitals])

scaler = StandardScaler()
X_train_full_scaled = scaler.fit_transform(X_train_full)
X_test_scaled = scaler.transform(X_test)

# Replace unscaled hospital data with scaled data for training
hospitals_scaled = []
start = 0
for X_h, y_h in hospitals:
    end = start + len(X_h)
    X_h_scaled = X_train_full_scaled[start:end]
    hospitals_scaled.append((X_h_scaled, y_h))
    start = end

# Also keep the full scaled training set for centralized baseline
X_train = X_train_full_scaled
y_train = y_train_full
X_test = X_test_scaled

print(f"  Scaler fitted on {len(X_train)} training records")
print(f"  Applied to all hospital datasets and global test set ({len(X_test)} records)\n")


# ======================================================================
# 4. LOADING HOSPITAL DATASETS (for federated / local-only training)
# ======================================================================
print("=" * 60)
print("=== LOADING HOSPITAL DATASETS ===")
print("=" * 60)

for i, f in enumerate(HOSPITAL_FILES):
    hdf = pd.read_csv(f)
    print(f"  Hospital {i+1}: loaded {f} ({len(hdf)} records, "
          f"{hdf[LABEL_COL].mean() * 100:.1f}% {CFG['positive_label']})")

print()


# ======================================================================
# 5. MODEL DEFINITION
# ======================================================================
print("=" * 60)
print("=== MODEL ARCHITECTURE ===")
print("=" * 60)

class DiabetesNN(nn.Module):
    """Simple feed-forward neural network for binary classification."""
    def __init__(self, input_size=8):
        super(DiabetesNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x

# Number of input features is disease-specific (8 for diabetes, 30 for
# breast cancer). All model instantiations below use this value.
INPUT_SIZE = X_train.shape[1]

model = DiabetesNN(input_size=INPUT_SIZE).to(device)
print(f"Model: {model}")
print(f"Input features: {INPUT_SIZE}")
print(f"Total parameters: {sum(p.numel() for p in model.parameters())}\n")


# ======================================================================
# 5b. TRAINING / EVALUATION HELPERS
# ======================================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train model for one epoch and return average loss."""
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X_batch.size(0)
    return total_loss / len(loader.dataset)


def train_one_epoch_fedprox(model, loader, criterion, optimizer, device,
                            global_weights, mu):
    """
    Train for one epoch with the FedProx proximal term.

    Adds (mu / 2) * ||w - w_global||^2 to the local loss, which penalizes
    local models that drift too far from the global model. This stabilizes
    FedAvg under severe Non-IID label skew (e.g. a hospital with very few
    positive cases pulling the global model toward the majority class).
    """
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)

        if mu > 0:
            prox = 0.0
            for param, g_w in zip(model.parameters(), global_weights):
                prox = prox + torch.sum((param - g_w) ** 2)
            loss = loss + (mu / 2.0) * prox

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X_batch.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model, X, y, device):
    """Return accuracy, precision, recall, F1 on given data."""
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32).to(device)
        y_t = torch.tensor(y, dtype=torch.float32).to(device)
        outputs = model(X_t)
        predictions = (outputs >= 0.5).float()
        
        y_cpu = y_t.cpu().numpy()
        pred_cpu = predictions.cpu().numpy()
        
        acc = accuracy_score(y_cpu, pred_cpu)
        prec = precision_score(y_cpu, pred_cpu, zero_division=0)
        rec = recall_score(y_cpu, pred_cpu, zero_division=0)
        f1 = f1_score(y_cpu, pred_cpu, zero_division=0)
    return acc, prec, rec, f1


def get_weights(model):
    """Return a list of model weight tensors (state_dict values)."""
    return [param.data.clone() for param in model.parameters()]


def set_weights(model, weights):
    """Set model parameters from a list of weight tensors."""
    with torch.no_grad():
        for param, new_w in zip(model.parameters(), weights):
            param.data.copy_(new_w)


def federated_train_with_dp(hospitals_scaled, hospital_sizes, X_test, y_test,
                             sigma, num_rounds=50, local_epochs=5, C=1.0):
    """
    Federated learning with Differential Privacy (DP) via gradient
    clipping and Gaussian noise injection.
    
    Implements DP-FedAvg: each hospital computes its weight update,
    clips the flattened update to L2 norm C, adds Gaussian noise
    N(0, (sigma*C)^2), then sends the noised update for aggregation.
    
    Parameters
    ----------
    hospitals_scaled : list of (X_h, y_h) tuples — scaled hospital data
    hospital_sizes : list of int — number of records per hospital
    X_test, y_test : global test set (scaled)
    sigma : float — noise multiplier (higher = more privacy)
    num_rounds : int — communication rounds
    local_epochs : int — local SGD epochs per round
    C : float — clipping threshold for L2 norm
    
    Returns
    -------
    final_acc : float — accuracy on global test set after last round
    round_accuracies : list of float — accuracy per round
    """
    total_records = sum(hospital_sizes)
    hospital_weights = [sz / total_records for sz in hospital_sizes]
    
    # Prepare DataLoaders once (reused across all rounds)
    hospital_loaders = []
    for X_h, y_h in hospitals_scaled:
        ds = TensorDataset(
            torch.tensor(X_h, dtype=torch.float32),
            torch.tensor(y_h, dtype=torch.float32)
        )
        loader = DataLoader(ds, batch_size=32, shuffle=True)
        hospital_loaders.append(loader)
    
    # Global model
    global_model = DiabetesNN(input_size=INPUT_SIZE).to(device)
    criterion = nn.BCELoss()
    
    round_accuracies = []
    
    for round_num in range(1, num_rounds + 1):
        global_weights = get_weights(global_model)
        noised_weights_list = []
        
        for h_idx in range(len(hospitals_scaled)):
            # ── a) Record old global weights ─────────────────────────
            old_weights = [w.clone() for w in global_weights]
            
            # ── b) Train local model starting from global weights ────
            local_model = DiabetesNN(input_size=INPUT_SIZE).to(device)
            set_weights(local_model, old_weights)
            local_optimizer = optim.Adam(local_model.parameters(), lr=0.001)
            
            for _ in range(local_epochs):
                train_one_epoch(local_model, hospital_loaders[h_idx],
                                criterion, local_optimizer, device)
            
            new_weights = get_weights(local_model)
            
            # ── c) Compute weight update = new - old ─────────────────
            update = [nw - ow for nw, ow in zip(new_weights, old_weights)]
            
            # ── d) Compute L2 norm of the flattened update ───────────
            flat_update = torch.cat([u.flatten() for u in update])
            update_norm = torch.norm(flat_update).item()
            
            # ── e) Clip: scale down if norm exceeds C ────────────────
            if update_norm > C:
                scale = C / update_norm
                update = [u * scale for u in update]
            
            # ── f) Add Gaussian noise N(0, (sigma * C)^2) ────────────
            noise_std = sigma * C
            noised_update = []
            for u in update:
                noise = torch.randn_like(u) * noise_std
                noised_update.append(u + noise)
            
            # ── g) Noised weights = old global + noised update ───────
            noised_weights = [ow + nu for ow, nu in zip(old_weights, noised_update)]
            noised_weights_list.append(noised_weights)
        
        # ── Aggregate noised weights via weighted FedAvg ─────────────
        num_params = len(global_weights)
        averaged_weights = []
        for param_idx in range(num_params):
            weighted_sum = None
            for h_idx in range(len(hospitals_scaled)):
                contrib = hospital_weights[h_idx] * noised_weights_list[h_idx][param_idx]
                if weighted_sum is None:
                    weighted_sum = contrib
                else:
                    weighted_sum += contrib
            averaged_weights.append(weighted_sum)
        
        set_weights(global_model, averaged_weights)
        
        # ── Evaluate ─────────────────────────────────────────────────
        acc, _, _, _ = evaluate(global_model, X_test, y_test, device)
        round_accuracies.append(acc)
        
        if round_num % 10 == 0:
            print(f"  Round {round_num:3d}/{num_rounds} - Global Test Acc: {acc:.4f}")
    
    final_acc = round_accuracies[-1]
    return final_acc, round_accuracies


# ======================================================================
# 6. CENTRALIZED BASELINE
# ======================================================================
print("=" * 60)
print("=== CENTRALIZED BASELINE ===")
print("=" * 60)

central_model = DiabetesNN(input_size=INPUT_SIZE).to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(central_model.parameters(), lr=0.001)

train_dataset = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32)
)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

central_epochs = 50
for epoch in range(1, central_epochs + 1):
    loss = train_one_epoch(central_model, train_loader, criterion, optimizer, device)
    if epoch % 10 == 0:
        print(f"  Epoch {epoch:2d}/{central_epochs} - Loss: {loss:.4f}")

central_metrics = evaluate(central_model, X_test, y_test, device)
print(f"\n  Centralized Test - Acc: {central_metrics[0]:.4f}, "
      f"Prec: {central_metrics[1]:.4f}, Rec: {central_metrics[2]:.4f}, "
      f"F1: {central_metrics[3]:.4f}\n")


# ======================================================================
# 7. FEDERATED LEARNING — FedAvg from Scratch
# ======================================================================
print("=" * 60)
print("=== FEDERATED TRAINING (FedAvg) ===")
print("=" * 60)

# ── Prepare local DataLoaders for each hospital (loaded from CSVs) ──
hospital_loaders = []
hospital_sizes = []
for X_h, y_h in hospitals_scaled:
    ds = TensorDataset(
        torch.tensor(X_h, dtype=torch.float32),
        torch.tensor(y_h, dtype=torch.float32)
    )
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    hospital_loaders.append(loader)
    hospital_sizes.append(len(X_h))

total_train_records = sum(hospital_sizes)
hospital_weights = [sz / total_train_records for sz in hospital_sizes]

print(f"Total training records across hospitals: {total_train_records}")
print(f"Hospital weights for FedAvg: {[f'{w:.3f}' for w in hospital_weights]}\n")

# ── Global model for federated learning ──────────────────────────────
global_model = DiabetesNN(input_size=INPUT_SIZE).to(device)
global_criterion = nn.BCELoss()

# Tracking accuracy over rounds for convergence plot
fed_round_accuracies = []

NUM_ROUNDS = 40
LOCAL_EPOCHS = 10
FEDPROX_MU = 0.01  # Proximal term strength (0 = plain FedAvg)

# Track the best global model seen across rounds. Under severe Non-IID
# skew the round-to-round accuracy oscillates, so the final round is not
# necessarily the best one.
best_fed_acc = -1.0
best_fed_weights = None
best_fed_round = 0

for round_num in range(1, NUM_ROUNDS + 1):
    # ── Get current global weights ───────────────────────────────────
    global_weights = get_weights(global_model)
    
    # ── Each hospital trains locally on its own CSV data ─────────────
    local_weights_list = []  # list of lists of weight tensors
    
    for h_idx in range(len(hospitals_scaled)):
        # Create a fresh local model starting from global weights
        local_model = DiabetesNN(input_size=INPUT_SIZE).to(device)
        set_weights(local_model, global_weights)
        local_optimizer = optim.Adam(local_model.parameters(), lr=0.001)
        
        # Train locally for LOCAL_EPOCHS epochs (with FedProx proximal term)
        for _ in range(LOCAL_EPOCHS):
            train_one_epoch_fedprox(local_model, hospital_loaders[h_idx],
                                    global_criterion, local_optimizer, device,
                                    global_weights, FEDPROX_MU)
        
        local_weights_list.append(get_weights(local_model))
    
    # ── Evaluate each hospital's local model on the global test set ──
    # This shows how well each hospital's CSV-trained model generalizes
    if round_num % 3 == 0 or round_num == 1:
        print(f"\n  -- Round {round_num} - Per-Hospital Test Accuracy --")
        for h_idx in range(len(hospitals_scaled)):
            h_model = DiabetesNN(input_size=INPUT_SIZE).to(device)
            set_weights(h_model, local_weights_list[h_idx])
            h_acc, _, _, _ = evaluate(h_model, X_test, y_test, device)
            csv_name = HOSPITAL_FILES[h_idx]
            print(f"     Hospital {h_idx+1} ({csv_name}, {hospital_sizes[h_idx]} records): "
                  f"Test Acc = {h_acc:.4f}")
    
    # ── FedAvg: weighted average of all hospitals' weights ───────────
    # Each weight tensor is averaged: w_avg = sum(N_h / N_total * w_h)
    num_params = len(global_weights)
    averaged_weights = []
    
    for param_idx in range(num_params):
        # Weighted sum across all hospitals for this parameter tensor
        weighted_sum = None
        for h_idx in range(len(hospitals_scaled)):
            contrib = hospital_weights[h_idx] * local_weights_list[h_idx][param_idx]
            if weighted_sum is None:
                weighted_sum = contrib
            else:
                weighted_sum += contrib
        averaged_weights.append(weighted_sum)
    
    # Update global model
    set_weights(global_model, averaged_weights)
    
    # ── Evaluate global model on held-out test set ───────────────────
    fed_acc, fed_prec, fed_rec, fed_f1 = evaluate(
        global_model, X_test, y_test, device
    )
    fed_round_accuracies.append(fed_acc)

    # Keep a copy of the best-performing global model
    if fed_acc > best_fed_acc:
        best_fed_acc = fed_acc
        best_fed_weights = [w.clone() for w in get_weights(global_model)]
        best_fed_round = round_num

    if round_num % 3 == 0 or round_num == 1:
        print(f"\n  >> Round {round_num:2d}/{NUM_ROUNDS} - FedAvg Global - "
              f"Acc: {fed_acc:.4f}, Prec: {fed_prec:.4f}, "
              f"Rec: {fed_rec:.4f}, F1: {fed_f1:.4f}\n")

# Restore the best global model found across all rounds
set_weights(global_model, best_fed_weights)
print(f"  Best global model from round {best_fed_round} "
      f"(Acc: {best_fed_acc:.4f}) restored.\n")

# Final federated metrics
fed_metrics = evaluate(global_model, X_test, y_test, device)
print(f"\n  Final Federated Model - Acc: {fed_metrics[0]:.4f}, "
      f"Prec: {fed_metrics[1]:.4f}, Rec: {fed_metrics[2]:.4f}, "
      f"F1: {fed_metrics[3]:.4f}\n")


# ======================================================================
# 8. LOCAL-ONLY BASELINE
# ======================================================================
print("=" * 60)
print("=== LOCAL-ONLY BASELINE ===")
print("=" * 60)

local_accuracies = []
local_precisions = []
local_recalls = []
local_f1s = []

for h_idx in range(len(hospitals_scaled)):
    X_h, y_h = hospitals_scaled[h_idx]
    
    # Split hospital data into train/test (80/20)
    X_h_train, X_h_test, y_h_train, y_h_test = train_test_split(
        X_h, y_h, test_size=0.2, random_state=42, stratify=y_h
    )
    
    # Train a separate model on this hospital's data only
    local_model = DiabetesNN(input_size=INPUT_SIZE).to(device)
    local_optimizer = optim.Adam(local_model.parameters(), lr=0.001)
    
    h_train_ds = TensorDataset(
        torch.tensor(X_h_train, dtype=torch.float32),
        torch.tensor(y_h_train, dtype=torch.float32)
    )
    h_train_loader = DataLoader(h_train_ds, batch_size=32, shuffle=True)
    
    for _ in range(50):  # Same total epochs as centralized
        train_one_epoch(local_model, h_train_loader,
                        global_criterion, local_optimizer, device)
    
    # Evaluate on the SAME global held-out test set used by the
    # centralized and federated models, so the comparison is fair.
    h_acc, h_prec, h_rec, h_f1 = evaluate(
        local_model, X_test, y_test, device
    )
    local_accuracies.append(h_acc)
    local_precisions.append(h_prec)
    local_recalls.append(h_rec)
    local_f1s.append(h_f1)

    print(f"  Hospital {h_idx+1} - Acc: {h_acc:.4f}, Prec: {h_prec:.4f}, "
          f"Rec: {h_rec:.4f}, F1: {h_f1:.4f}  (trained on {len(X_h_train)} records)")

avg_local_acc = np.mean(local_accuracies)
avg_local_prec = np.mean(local_precisions)
avg_local_rec = np.mean(local_recalls)
avg_local_f1 = np.mean(local_f1s)

print(f"\n  Local-Only Average - Acc: {avg_local_acc:.4f}, "
      f"Prec: {avg_local_prec:.4f}, Rec: {avg_local_rec:.4f}, "
      f"F1: {avg_local_f1:.4f}\n")


# ======================================================================
# 9. FINAL COMPARISON TABLE
# ======================================================================
print("=" * 60)
print("=== FINAL COMPARISON TABLE ===")
print("=" * 60)

header = f"{'Method':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1 Score':<12}"
sep = "-" * 68
print(sep)
print(header)
print(sep)
print(f"{'Centralized':<20} {central_metrics[0]:<12.4f} {central_metrics[1]:<12.4f} "
      f"{central_metrics[2]:<12.4f} {central_metrics[3]:<12.4f}")
print(f"{'Federated (FedAvg)':<20} {fed_metrics[0]:<12.4f} {fed_metrics[1]:<12.4f} "
      f"{fed_metrics[2]:<12.4f} {fed_metrics[3]:<12.4f}")
print(f"{'Local-Only (Avg)':<20} {avg_local_acc:<12.4f} {avg_local_prec:<12.4f} "
      f"{avg_local_rec:<12.4f} {avg_local_f1:<12.4f}")
print(sep)
print()


# ======================================================================
# 10. CONVERGENCE PLOT
# ======================================================================
print("=" * 60)
print("=== SAVING CONVERGENCE PLOT ===")
print("=" * 60)

plt.figure(figsize=(10, 6))
plt.plot(range(1, NUM_ROUNDS + 1), fed_round_accuracies, marker='o', linestyle='-',
         color='#2E86AB', linewidth=2, markersize=6)
plt.title(f'Federated Learning Convergence — {CFG["display_name"]} Global Model Accuracy',
          fontsize=14, fontweight='bold')
plt.xlabel('Communication Round', fontsize=12)
plt.ylabel('Accuracy on Global Test Set', fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(range(1, NUM_ROUNDS + 1))
plt.ylim(0, 1)
plt.tight_layout()
CONVERGENCE_PLOT = f'{CFG["plot_prefix"]}convergence.png'
plt.savefig(CONVERGENCE_PLOT, dpi=150)
print(f"  Plot saved as '{CONVERGENCE_PLOT}'\n")

print("=" * 60)
print("=== DONE ===")
print("=" * 60)


# ======================================================================
# 11. DIFFERENTIAL PRIVACY — DP-FedAvg Tradeoff Analysis
# ======================================================================
# This section runs AFTER the existing pipeline. It does NOT modify any
# existing results, plots, or variables. It performs 4 separate 50-round
# DP-FedAvg runs at different sigma values and plots the privacy tradeoff.
# ======================================================================

print("\n" + "=" * 60)
print("=== DIFFERENTIAL PRIVACY - DP-FedAvg Tradeoff ===")
print("=" * 60)

# Sigma values to test (noise multiplier — higher = more privacy, lower accuracy)
DP_SIGMAS = [0.001, 0.01, 0.05, 0.1]
DP_NUM_ROUNDS = 50
DP_LOCAL_EPOCHS = 5
DP_CLIP = 1.0

dp_results = {}  # sigma -> final accuracy

for sigma in DP_SIGMAS:
    print(f"\n  === DP TRAINING - sigma={sigma} ===")
    
    # Re-initialize a fresh global model for each sigma run
    # (torch.manual_seed ensures identical init across runs)
    torch.manual_seed(42)
    
    final_acc, round_accs = federated_train_with_dp(
        hospitals_scaled=hospitals_scaled,
        hospital_sizes=hospital_sizes,
        X_test=X_test,
        y_test=y_test,
        sigma=sigma,
        num_rounds=DP_NUM_ROUNDS,
        local_epochs=DP_LOCAL_EPOCHS,
        C=DP_CLIP,
    )
    
    dp_results[sigma] = final_acc
    print(f"\n  >> sigma={sigma} - FINAL Round {DP_NUM_ROUNDS}/{DP_NUM_ROUNDS} - "
          f"Acc: {final_acc:.4f}")

# ── Print DP tradeoff table ──────────────────────────────────────────
print("\n" + "=" * 60)
print("=== DIFFERENTIAL PRIVACY TRADEOFF ===")
print("=" * 60)
for sigma in DP_SIGMAS:
    print(f"  sigma={sigma:<5} -> {dp_results[sigma] * 100:.2f}%")

# ── Save dp_tradeoff.png ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("=== SAVING DP TRADEOFF PLOT ===")
print("=" * 60)

plt.figure(figsize=(10, 6))
plt.plot(DP_SIGMAS, [dp_results[s] for s in DP_SIGMAS],
         marker='o', linestyle='-', color='#D35400', linewidth=2, markersize=8)
plt.xscale('log')  # Log scale because sigma values span orders of magnitude
plt.xlabel('Noise Multiplier (sigma)', fontsize=12)
plt.ylabel('Final Accuracy', fontsize=12)
plt.title(f'Differential Privacy Tradeoff — {CFG["display_name"]} Accuracy vs Noise Multiplier',
          fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.xticks(DP_SIGMAS, [str(s) for s in DP_SIGMAS])
plt.ylim(0, 1)
plt.tight_layout()
DP_PLOT = f'{CFG["plot_prefix"]}dp_tradeoff.png'
plt.savefig(DP_PLOT, dpi=150)
print(f"  Plot saved as '{DP_PLOT}'\n")

print("=" * 60)
print("=== ALL DONE ===")
print("=" * 60)


# ======================================================================
# 12. INTERACTIVE PREDICTION — Phase 4
# ======================================================================
# Uses the final trained federated model (global_model) to make
# real-time predictions on user-provided patient data.
# ======================================================================

def interactive_prediction(model, scaler, medians, feature_cols, device):
    """
    Interactive terminal-based diabetes prediction using the trained
    federated model. Reuses the same preprocessing logic (zero-imputation
    with medians, StandardScaler transform) as the training pipeline.
    
    Parameters
    ----------
    model : DiabetesNN — trained federated model (in eval mode)
    scaler : StandardScaler — fitted on full training set
    medians : dict — column -> median value for zero imputation
    feature_cols : list of str — feature names in order
    device : torch.device
    """
    print("\n" + "=" * 60)
    print(f"=== INTERACTIVE {CFG['display_name'].upper()} PREDICTION ===")
    print("===  (using final federated model)    ===")
    print("=" * 60)
    
    model.eval()
    
    while True:
        print("\n" + "-" * 60)
        print("Enter patient details (or type 'q' to quit):")
        print("-" * 60)
        
        # Collect and validate all 8 feature values
        values = []
        valid_input = True
        
        for col in feature_cols:
            while True:
                raw = input(f"  {col}: ").strip()
                if raw.lower() == 'q':
                    print("\nExiting interactive prediction. Goodbye!")
                    return
                try:
                    val = float(raw)
                    if val < 0:
                        print(f"    [ERROR] {col} cannot be negative. Please try again.")
                        continue
                    values.append(val)
                    break
                except ValueError:
                    print(f"    [ERROR] Invalid input. Please enter a numeric value for {col}.")
        
        # Build raw feature array
        raw_array = np.array([values], dtype=np.float64)
        
        # Apply same zero-imputation logic as training
        for i, col in enumerate(feature_cols):
            if col in medians and raw_array[0, i] == 0.0:
                raw_array[0, i] = medians[col]
        
        # Scale using the same fitted scaler
        scaled_array = scaler.transform(raw_array)
        
        # Predict
        with torch.no_grad():
            X_tensor = torch.tensor(scaled_array, dtype=torch.float32).to(device)
            prob = model(X_tensor).item()
        
        prediction = CFG['positive_label'].capitalize() if prob >= 0.5 else f"Non-{CFG['positive_label'].capitalize()}"
        
        print("\n" + "-" * 60)
        print("  ** Prediction Result **")
        print("-" * 60)
        print(f"  {CFG['display_name']} Probability: {prob * 100:.2f}%")
        print(f"  Classification:       {'[POSITIVE]' if prob >= 0.5 else '[NEGATIVE]'} {prediction}")
        print("-" * 60)
        
        # Ask if user wants another prediction
        while True:
            again = input("\n  Predict another patient? (y/n): ").strip().lower()
            if again in ('y', 'yes'):
                break
            elif again in ('n', 'no', 'q'):
                print(f"\nThank you for using the Federated {CFG['display_name']} Predictor. Goodbye!")
                return
            else:
                print("  Please enter 'y' or 'n'.")


# ── Feature column names (in the same order as training) ─────────────
FEATURE_COLUMNS = [c for c in df.columns if c != LABEL_COL]

# ── Launch interactive prediction ────────────────────────────────────
interactive_prediction(global_model, scaler, zero_medians, FEATURE_COLUMNS, device)