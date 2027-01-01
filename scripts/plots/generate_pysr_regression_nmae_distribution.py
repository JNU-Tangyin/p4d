#!/usr/bin/env python3
"""
NMAE Distribution by Value Range Plot (PySR Regression Version)
Based on fold 5 PySR regression results.
Computes prediction via sympy evaluation of stored expression, then
plots Normalized Mean Absolute Error (NMAE) per value bucket.
"""

import json
import sys
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Add project path
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / 'src'))

from src.data_preprocessing import load_and_preprocess_data
from config.image_paths import IMAGE_PATHS

# Matplotlib params
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style('whitegrid')

# ---------- Configuration ----------
FOLD_ID = 5
RESULTS_FILE = (
    PROJECT_ROOT
    / 'results/investment_decision/regression_cv/regression_cv_results_10fold_20260702_085947.json'
)
TARGET_COLUMN = '预期利润额（万元）'
DATASET_NAME = 'investment_decision'
OUTPUT_DIR = pathlib.Path(IMAGE_PATHS.get('pysr_pca_analysis', PROJECT_ROOT / 'figures/pysr'))


def load_fold_data(fold_id):
    """Load specific fold result from regression CV JSON."""
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"Regression CV results not found: {RESULTS_FILE}")

    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for fr in data.get('fold_results', []):
        if fr.get('fold_id') == fold_id and fr.get('status') == 'success':
            return fr, data

    raise RuntimeError(f"Fold {fold_id} not found or not successful in {RESULTS_FILE}")


def load_regression_dataset():
    """Load regression dataset matching the CV experiment configuration."""
    X, y, df, _, groups = load_and_preprocess_data(
        dataset_name=DATASET_NAME,
        target_column=TARGET_COLUMN,
        task_type='regression',
        apply_scaling=False,
        augmentation=True,
        return_groups=True,
    )
    return X, y, groups


def evaluate_expression(expr_str, X):
    """Evaluate PySR expression with numpy fallback for compatibility.

    Uses sympy.lambdify first; on failure falls back to numpy-namespace eval.
    Returns real-valued numpy array with NaN/Inf cleaned.
    """
    print(f"  Expression: {expr_str[:120]}{'...' if len(expr_str) > 120 else ''}")

    n_features = X.shape[1]
    symbols = [f'x{i}' for i in range(n_features)]

    # Attempt 1: sympy.lambdify with explicit numpy module
    try:
        import sympy as sp
        expr = sp.sympify(expr_str)
        sym_symbols = sp.symbols(symbols)
        func = sp.lambdify(sym_symbols, expr, modules=['numpy'])
        results = func(*[X[:, i] for i in range(n_features)])
        if np.iscomplexobj(results):
            results = np.real(results)
        results = np.nan_to_num(results, nan=0.0, posinf=0.0, neginf=0.0)
        return results
    except Exception as e:
        print(f"  [sympy.lambdify failed: {e}] -> falling back to numpy eval")

    # Attempt 2: numpy-namespace string eval
    safe_globals = {'__builtins__': None}
    safe_names = {
        'exp': np.exp, 'sin': np.sin, 'cos': np.cos, 'tan': np.tan,
        'log': np.log, 'log10': np.log10, 'sqrt': np.sqrt,
        'abs': np.abs, 'pi': np.pi, 'e': np.e,
    }
    local_dict = {name: X[:, i] for i, name in enumerate(symbols)}
    try:
        results = eval(expr_str, safe_globals, {**safe_names, **local_dict})
        results = np.asarray(results, dtype=float)
        results = np.nan_to_num(results, nan=0.0, posinf=0.0, neginf=0.0)
        return results
    except Exception as e:
        print(f"  [numpy eval failed: {e}] -> returning zeros")
        return np.zeros(X.shape[0])


def compute_fold5_predictions():
    """Reproduce fold 5 preprocessing pipeline and compute predictions."""
    print("=" * 70)
    print(f"NMAE Distribution Visualization - PySR Regression Fold {FOLD_ID}")
    print("=" * 70)

    # 1. Load fold config
    print(f"\n[Step 1] Loading fold {FOLD_ID} configuration from JSON")
    fold_data, cv_data = load_fold_data(FOLD_ID)
    print(f"  Augmentation: {cv_data.get('augmentation')}")
    print(f"  CV method: {cv_data.get('cv_method')}")
    print(f"  Train samples: {fold_data.get('n_train_samples')}")
    print(f"  Test samples: {fold_data.get('n_test_samples')}")
    print(f"  Selected features ({fold_data.get('n_selected_features')}): "
          f"{fold_data.get('selected_features')[:5]}...")

    expr_str = fold_data['expression']
    train_idx = fold_data['train_indices']
    test_idx = fold_data['test_indices']
    selected_features = fold_data['selected_features']

    # 2. Load dataset
    print(f"\n[Step 2] Loading regression dataset")
    X, y, groups = load_regression_dataset()
    print(f"  X shape: {X.shape}, y shape: {y.shape}")
    print(f"  y range: {y.min():.2f} - {y.max():.2f}")

    # 3. Reproduce fold preprocessing: feature selection + fold-wise scaling
    print(f"\n[Step 3] Reproducing fold {FOLD_ID} preprocessing pipeline")
    X_selected = X[:, selected_features]
    X_train_selected = X_selected[train_idx]
    scaler = StandardScaler()
    scaler.fit(X_train_selected)  # fit ONLY on train fold
    X_selected_scaled = scaler.transform(X_selected)
    print(f"  StandardScaler fit on train fold ({len(train_idx)} samples)")
    print(f"  Scaled X range: [{X_selected_scaled.min():.3f}, {X_selected_scaled.max():.3f}]")

    # 4. Evaluate expression
    print(f"\n[Step 4] Evaluating PySR expression on all {len(y)} samples")
    y_pred = evaluate_expression(expr_str, X_selected_scaled)
    print(f"  y_pred range: [{y_pred.min():.3f}, {y_pred.max():.3f}]")
    print(f"  y_pred mean: {y_pred.mean():.3f}, std: {y_pred.std():.3f}")

    # 5. Quick sanity-check vs recorded metrics on test fold
    from src.evaluation import get_regression_metrics
    test_metrics_recomputed = get_regression_metrics(y[test_idx], y_pred[test_idx])
    test_metrics_recorded = fold_data['test_metrics']
    print(f"\n[Step 5] Sanity check on test fold:")
    print(f"  R2   recomputed={test_metrics_recomputed['R-squared']:.4f} "
          f"recorded={test_metrics_recorded['R-squared']:.4f}")
    print(f"  RMSE recomputed={test_metrics_recomputed['RMSE']:.4f} "
          f"recorded={test_metrics_recorded['RMSE']:.4f}")
    print(f"  MAE  recomputed={test_metrics_recomputed['MAE']:.4f} "
          f"recorded={test_metrics_recorded['MAE']:.4f}")

    return y, y_pred, train_idx, test_idx, expr_str, fold_data


def create_nmae_distribution_plot(y, y_pred, fold_data, save=True):
    """Plot NMAE (%) per y-value bucket, with sample size annotations."""
    print("\n[Step 6] Creating NMAE distribution plot")

    residuals = y - y_pred
    abs_errors = np.abs(residuals)
    y_range = y.max() - y.min()
    nmae_per_sample = (abs_errors / y_range) * 100

    print(f"  Normalization factor (y range): {y_range:.2f}")
    print(f"  Overall NMAE: {nmae_per_sample.mean():.2f}%")
    print(f"  Median NMAE: {np.median(nmae_per_sample):.2f}%")
    print(f"  Std NMAE: {nmae_per_sample.std():.2f}%")

    # Define value bins - adaptive to data range
    bins = [0, 500, 1000, 1500, 2000, 4000]
    bin_labels = ['0-500', '500-1000', '1000-1500', '1500-2000', '2000+']

    df_plot = pd.DataFrame({'y_true': y, 'nmae': nmae_per_sample})
    df_plot['value_bin'] = pd.cut(df_plot['y_true'], bins=bins, labels=bin_labels, right=False)

    stats_by_bin = df_plot.groupby('value_bin', observed=False).agg(
        nmae_mean=('nmae', 'mean'),
        n=('y_true', 'count'),
    )

    print("\n  NMAE by value range:")
    for label in bin_labels:
        row = stats_by_bin.loc[label]
        print(f"    {label:>12}: NMAE={row['nmae_mean']:.2f}%  n={int(row['n'])}")

    # Plot
    fig, ax = plt.subplots(figsize=(9, 7))
    x = np.arange(len(bin_labels))
    width = 0.5

    bars = ax.bar(x, stats_by_bin['nmae_mean'], width,
                  label='NMAE (%)', color='#FF6B6B', alpha=0.8,
                  edgecolor='black', linewidth=1)

    for i, bar in enumerate(bars):
        nmae_val = stats_by_bin['nmae_mean'].iloc[i]
        n_val = stats_by_bin['n'].iloc[i]
        if nmae_val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                    f'{nmae_val:.1f}%', ha='center', va='bottom',
                    fontsize=11, fontweight='bold')
        ax.text(i, bar.get_height() + max(stats_by_bin['nmae_mean']) * 0.05,
                f'n={int(n_val)}', ha='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    tm = fold_data['test_metrics']
    rmse_pct = tm['RMSE'] / y_range * 100
    mae_pct = tm['MAE'] / y_range * 100
    ax.set_xlabel('Profit Value Range (10K CNY)', fontsize=12)
    ax.set_ylabel('Normalized Mean Absolute Error (%)', fontsize=12)
    ax.set_title(
        f'PySR Regression: NMAE Distribution by Value Range\n'
        f'(Fold {fold_data["fold_id"]}, '
        f'RMSE={rmse_pct:.2f}%, MAE={mae_pct:.2f}%)',
        fontsize=13, fontweight='bold'
    )
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_file = OUTPUT_DIR / f'PySR_Regression_NMAE_Distribution_Fold{fold_data["fold_id"]}.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"\n  Saved: {output_file}")
        plt.close()
        return output_file
    plt.close()
    return None


def main():
    try:
        y, y_pred, train_idx, test_idx, expr_str, fold_data = compute_fold5_predictions()
        output = create_nmae_distribution_plot(y, y_pred, fold_data, save=True)
        print("\n" + "=" * 70)
        print("SUCCESS: NMAE distribution plot generated.")
        print("=" * 70)
        print(f"Output: {output}")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
