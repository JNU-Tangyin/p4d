#!/usr/bin/env python3
"""
Run PySR regression fold 5 with per-generation history recording.

Strategy: split niterations=100 into 100 single-iteration fits with
warm_start=True, recording model.equations_ state after each generation.

Output: results/investment_decision/regression_cv/regression_fold5_training_history.csv
"""

import json
import sys
import time
import pathlib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

PROJECT_ROOT = pathlib.Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / 'src'))

from src.data_preprocessing import load_and_preprocess_data
from src.evaluation import get_regression_metrics

# ---------- Configuration ----------
FOLD_ID = 5
TOTAL_ITERS = 100
POPULATIONS = 15
RANDOM_STATE = 42
TARGET_COLUMN = '预期利润额（万元）'
DATASET_NAME = 'investment_decision'
RESULTS_FILE = (
    PROJECT_ROOT
    / 'results/investment_decision/regression_cv/regression_cv_results_10fold_20260702_085947.json'
)
OUT_CSV = (
    PROJECT_ROOT
    / 'results/investment_decision/regression_cv/regression_fold5_training_history.csv'
)


def load_fold5_split():
    """Reproduce fold 5 data split + preprocessing (matching E4_regression_cv.py)."""
    print(f"[Step 1] Loading fold {FOLD_ID} configuration from JSON")
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"CV results not found: {RESULTS_FILE}")

    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    fold5 = None
    for fr in data.get('fold_results', []):
        if fr.get('fold_id') == FOLD_ID and fr.get('status') == 'success':
            fold5 = fr
            break
    if fold5 is None:
        raise RuntimeError(f"Fold {FOLD_ID} not found")

    print(f"  Train samples: {fold5['n_train_samples']}, Test samples: {fold5['n_test_samples']}")
    print(f"  Selected features ({fold5['n_selected_features']}): "
          f"{fold5['selected_features'][:5]}...")

    print(f"\n[Step 2] Loading dataset (augmentation=True)")
    X, y, _, _, groups = load_and_preprocess_data(
        dataset_name=DATASET_NAME,
        target_column=TARGET_COLUMN,
        task_type='regression',
        apply_scaling=False,
        augmentation=True,
        return_groups=True,
    )
    print(f"  X shape: {X.shape}, y shape: {y.shape}")

    train_idx = fold5['train_indices']
    test_idx = fold5['test_indices']
    selected = fold5['selected_features']

    X_train = X[train_idx][:, selected]
    X_test = X[test_idx][:, selected]
    y_train = y[train_idx]
    y_test = y[test_idx]
    print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")

    print(f"\n[Step 3] Fold-wise standardization (fit on train only)")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"  Scaled X_train range: [{X_train_scaled.min():.3f}, {X_train_scaled.max():.3f}]")

    return X_train_scaled, y_train, X_test_scaled, y_test, fold5


def run_with_history(X_train, y_train, X_test, y_test):
    """Run PySR with warm_start=True, recording per-generation state."""
    from pysr import PySRRegressor

    n_features = X_train.shape[1]
    print(f"\n[Step 4] Setting up PySR with warm_start=True")
    print(f"  Total iterations: {TOTAL_ITERS}")
    print(f"  Populations: {POPULATIONS}")
    print(f"  Features: {n_features}")
    print(f"  Seed: {RANDOM_STATE + FOLD_ID}")

    model = PySRRegressor(
        niterations=1,
        populations=POPULATIONS,
        random_state=RANDOM_STATE + FOLD_ID,
        deterministic=True,
        parallelism='serial',
        unary_operators=["sin", "cos", "exp", "log", "sqrt"],
        binary_operators=["+", "-", "*", "/"],
        elementwise_loss="loss(x, y) = (x - y)^2",
        warm_start=True,
        progress=False,
        verbosity=0,
    )

    history = []
    t0 = time.time()
    X_names = [f'x{i}' for i in range(n_features)]

    print(f"\n[Step 5] Starting iteration loop")
    print(f"{'Gen':>4} {'Loss':>14} {'TestR2':>8} {'TrainR2':>8} "
          f"{'MaxC':>5} {'MeanC':>6} {'#cand':>6} {'Time':>7}")
    print("-" * 70)

    for gen in range(1, TOTAL_ITERS + 1):
        try:
            model.fit(X_train, y_train, variable_names=X_names)
        except Exception as e:
            print(f"  [Gen {gen}] fit failed: {e}")
            continue

        eqs = model.equations_
        if eqs is None or len(eqs) == 0:
            print(f"  [Gen {gen}] empty equations_")
            continue

        # Extract metrics
        loss_col = 'loss' if 'loss' in eqs.columns else 'Loss'
        cx_col = 'complexity' if 'complexity' in eqs.columns else 'Complexity'

        losses = eqs[loss_col].astype(float).values
        complexities = eqs[cx_col].astype(int).values
        best_idx = int(np.argmin(losses))

        # Predictions
        try:
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            train_r2 = float(r2_score(y_train, y_train_pred))
            test_r2 = float(r2_score(y_test, y_test_pred))
        except Exception as e:
            print(f"  [Gen {gen}] predict failed: {e}")
            train_r2 = test_r2 = float('nan')

        elapsed = time.time() - t0
        record = {
            'generation': gen,
            'elapsed_sec': elapsed,
            'best_loss': float(losses[best_idx]),
            'min_loss': float(losses.min()),
            'avg_loss': float(losses.mean()),
            'best_complexity': int(complexities[best_idx]),
            'max_complexity': int(complexities.max()),
            'mean_complexity': float(complexities.mean()),
            'n_candidates': int(len(eqs)),
            'train_r2': train_r2,
            'test_r2': test_r2,
        }
        history.append(record)
        print(f"{gen:>4d} {record['best_loss']:>14.2f} {test_r2:>8.4f} {train_r2:>8.4f} "
              f"{record['max_complexity']:>5d} {record['mean_complexity']:>6.1f} "
              f"{record['n_candidates']:>6d} {elapsed:>6.1f}s")

    df_history = pd.DataFrame(history)
    df_history.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
    print(f"\n[Step 6] Saved history to: {OUT_CSV}")
    print(f"  Total generations recorded: {len(df_history)}")
    print(f"  Final best loss: {df_history['best_loss'].iloc[-1]:.2f}")
    print(f"  Final test R2: {df_history['test_r2'].iloc[-1]:.4f}")

    return df_history, model


def main():
    print("=" * 70)
    print(f"PySR Regression Fold {FOLD_ID} - Training History Recording")
    print("=" * 70)

    X_train, y_train, X_test, y_test, fold5 = load_fold5_split()
    df_history, model = run_with_history(X_train, y_train, X_test, y_test)

    # Compare final state with recorded metrics
    print("\n" + "=" * 70)
    print("Sanity Check vs JSON")
    print("=" * 70)
    recorded = fold5['test_metrics']
    final_test_r2 = df_history['test_r2'].iloc[-1]
    final_loss = df_history['best_loss'].iloc[-1]
    print(f"  Recorded test R2:  {recorded['R-squared']:.4f}")
    print(f"  Recomputed test R2 (final gen): {final_test_r2:.4f}")
    print(f"  Recorded RMSE: {recorded['RMSE']:.2f}")
    print(f"  Recorded MAE:  {recorded['MAE']:.2f}")
    print(f"  Final best training loss: {final_loss:.2f}")

    # Compute final test metrics from last generation
    y_test_pred = model.predict(X_test)
    final_metrics = get_regression_metrics(y_test, y_test_pred)
    print(f"  Recomputed final test RMSE: {final_metrics['RMSE']:.2f}")
    print(f"  Recomputed final test MAE:  {final_metrics['MAE']:.2f}")

    print("\n" + "=" * 70)
    print("SUCCESS: training history recorded.")
    print(f"Output: {OUT_CSV}")
    print("=" * 70)


if __name__ == '__main__':
    main()
