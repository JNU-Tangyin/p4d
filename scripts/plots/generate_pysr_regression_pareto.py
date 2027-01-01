#!/usr/bin/env python3
"""
PySR Regression Pareto Front Visualization
Based on PySR's hall_of_fame.csv from fold 5 regression CV run.

Since PySR is evolutionary (no per-epoch time series), this plot replaces
PhySO-style training-convergence curves with a Pareto-front focused 4-panel layout:
  1. Complexity vs Loss Pareto front (linear scale)
  2. Complexity vs Loss (log scale, emphasizing convergence)
  3. Marginal improvement per complexity step (delta loss)
  4. Top-N candidate expressions by loss (horizontal bar)
"""

import json
import sys
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

from config.image_paths import IMAGE_PATHS

# ---------- Configuration ----------
FOLD_ID = 5
# Hall-of-fame directory for fold 5 of regression CV run (2026-07-02 08:54:06)
HOF_FILE = PROJECT_ROOT / 'outputs/20260702_085406_cCVLkE/hall_of_fame.csv'
CV_RESULTS_FILE = (
    PROJECT_ROOT
    / 'results/investment_decision/regression_cv/regression_cv_results_10fold_20260702_085947.json'
)
OUTPUT_DIR = pathlib.Path(IMAGE_PATHS.get('pysr_pca_analysis', PROJECT_ROOT / 'figures/pysr'))


def load_hall_of_fame():
    """Load PySR hall_of_fame.csv."""
    if not HOF_FILE.exists():
        raise FileNotFoundError(f"hall_of_fame.csv not found: {HOF_FILE}")
    df = pd.read_csv(HOF_FILE)
    df = df.sort_values('Complexity').reset_index(drop=True)
    print(f"  Loaded {len(df)} candidate expressions from: {HOF_FILE}")
    print(f"  Complexity range: {df['Complexity'].min()} - {df['Complexity'].max()}")
    print(f"  Loss range: {df['Loss'].min():.4f} - {df['Loss'].max():.4f}")
    return df


def load_fold_test_metrics():
    """Load fold 5 test metrics from regression CV JSON."""
    if not CV_RESULTS_FILE.exists():
        return None
    with open(CV_RESULTS_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    for fr in data.get('fold_results', []):
        if fr.get('fold_id') == FOLD_ID and fr.get('status') == 'success':
            return fr['test_metrics']
    return None


def plot_pareto_4panel(df, test_metrics):
    """Plot 4-panel Pareto-front visualization."""
    print("\n[Step] Generating 4-panel Pareto visualization")

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle(
        f'PySR Regression: Pareto Front Analysis (Fold {FOLD_ID})',
        fontsize=16, fontweight='bold', y=0.995
    )

    complexity = df['Complexity'].values
    loss = df['Loss'].values

    # Highlight key points
    idx_min_loss = int(np.argmin(loss))
    idx_min_complexity = int(np.argmin(complexity))
    # "Knee" point: where marginal improvement starts diminishing
    # Simple knee heuristic: max distance from line connecting first and last point
    if len(complexity) >= 3:
        c_norm = (complexity - complexity.min()) / (complexity.max() - complexity.min())
        l_norm = (loss - loss.min()) / (loss.max() - loss.min())
        # Distance from line c_norm=0, l_norm=1 to c_norm=1, l_norm=0
        # Line: l_norm + c_norm = 1  ->  point distance = |c_norm + l_norm - 1| / sqrt(2)
        distances = np.abs(c_norm + l_norm - 1) / np.sqrt(2)
        idx_knee = int(np.argmax(distances))
    else:
        idx_knee = idx_min_loss

    # ========== Panel 1: Pareto front (linear) ==========
    ax1 = axes[0, 0]
    ax1.plot(complexity, loss, '-', color='#888888', linewidth=1.5, alpha=0.7, zorder=1)
    ax1.scatter(complexity, loss, s=90, c='steelblue', edgecolors='black',
                linewidths=1.0, zorder=3, label='Pareto candidates')

    # Annotate key points
    ax1.scatter(complexity[idx_min_loss], loss[idx_min_loss],
                s=180, c='red', marker='*', edgecolors='darkred',
                linewidths=1.5, zorder=4, label=f'Best loss (c={complexity[idx_min_loss]})')
    ax1.scatter(complexity[idx_knee], loss[idx_knee],
                s=180, c='orange', marker='D', edgecolors='darkorange',
                linewidths=1.5, zorder=4, label=f'Knee (c={complexity[idx_knee]})')

    ax1.set_xlabel('Expression Complexity', fontsize=12)
    ax1.set_ylabel('Loss (MSE)', fontsize=12)
    ax1.set_title('Pareto Front: Complexity vs Loss', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10, loc='upper right')
    ax1.grid(True, alpha=0.3)

    # ========== Panel 2: Pareto front (log scale) ==========
    ax2 = axes[0, 1]
    ax2.semilogy(complexity, loss, '-', color='#888888', linewidth=1.5, alpha=0.7, zorder=1)
    ax2.scatter(complexity, loss, s=90, c='steelblue', edgecolors='black',
                linewidths=1.0, zorder=3)
    ax2.scatter(complexity[idx_min_loss], loss[idx_min_loss],
                s=180, c='red', marker='*', edgecolors='darkred',
                linewidths=1.5, zorder=4)
    ax2.scatter(complexity[idx_knee], loss[idx_knee],
                s=180, c='orange', marker='D', edgecolors='darkorange',
                linewidths=1.5, zorder=4)

    # Annotate the loss reduction ratio
    reduction = loss[idx_min_loss] / loss[0]
    ax2.text(0.05, 0.05, f'Loss reduction: {reduction:.1%}',
             transform=ax2.transAxes, fontsize=11,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax2.set_xlabel('Expression Complexity', fontsize=12)
    ax2.set_ylabel('Loss (MSE, log scale)', fontsize=12)
    ax2.set_title('Log-scale Convergence', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, which='both')

    # ========== Panel 3: Marginal improvement ==========
    ax3 = axes[1, 0]
    delta_c = np.diff(complexity)
    delta_l = -np.diff(loss)  # positive = improvement
    pct_improvement = delta_l / loss[:-1] * 100
    mid_c = (complexity[:-1] + complexity[1:]) / 2

    bars = ax3.bar(mid_c, pct_improvement, width=delta_c * 0.6,
                   color='#FF6B6B', alpha=0.8, edgecolor='black', linewidth=0.8)
    for bar, pct in zip(bars, pct_improvement):
        if pct > 0.5:
            ax3.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                     f'{pct:.1f}%', ha='center', va='bottom',
                     fontsize=9, fontweight='bold')

    ax3.set_xlabel('Expression Complexity (midpoint)', fontsize=12)
    ax3.set_ylabel('Marginal Loss Improvement (%)', fontsize=12)
    ax3.set_title('Per-step Loss Reduction', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')

    # ========== Panel 4: Top-N candidates by loss ==========
    ax4 = axes[1, 1]
    top_n = min(8, len(df))
    df_top = df.nsmallest(top_n, 'Loss').sort_values('Loss', ascending=True)

    # Build short labels
    def short_eq(s, maxlen=45):
        s = str(s)
        return s if len(s) <= maxlen else s[:maxlen - 3] + '...'

    labels = [f"c={row['Complexity']:.0f}  {short_eq(row['Equation'])}"
              for _, row in df_top.iterrows()]
    colors_gradient = plt.cm.viridis(np.linspace(0.2, 0.8, top_n))

    y_pos = np.arange(top_n)
    ax4.barh(y_pos, df_top['Loss'].values, color=colors_gradient,
             edgecolor='black', linewidth=0.8)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(labels, fontsize=8, fontfamily='monospace')
    ax4.invert_yaxis()
    ax4.set_xlabel('Loss (MSE)', fontsize=12)
    ax4.set_title(f'Top-{top_n} Candidate Expressions', fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='x')

    # Annotate loss values
    for i, (_, row) in enumerate(df_top.iterrows()):
        ax4.text(row['Loss'], i, f' {row["Loss"]:.1f}',
                 va='center', fontsize=9, fontweight='bold')

    # ========== Footer with test set metrics ==========
    if test_metrics is not None:
        footer = (f"Test set: R2={test_metrics['R-squared']:.4f}  "
                  f"RMSE={test_metrics['RMSE']:.2f}  MAE={test_metrics['MAE']:.2f}  "
                  f"(n_candidates={len(df)})")
        fig.text(0.5, 0.005, footer, ha='center', fontsize=10,
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout(rect=[0, 0.025, 1, 0.97])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / f'PySR_Regression_Pareto_Fold{FOLD_ID}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {output_file}")
    plt.close()
    return output_file


def print_summary(df):
    """Print Pareto-front summary statistics."""
    print("\n" + "=" * 70)
    print(f"Pareto Front Summary (Fold {FOLD_ID})")
    print("=" * 70)
    print(f"  Total candidates: {len(df)}")
    print(f"  Complexity range: {df['Complexity'].min()} - {df['Complexity'].max()}")
    print(f"  Loss range: {df['Loss'].min():.4f} - {df['Loss'].max():.4f}")
    print(f"  Simplest expr loss: {df['Loss'].iloc[0]:.4f}")
    print(f"  Lowest loss: {df['Loss'].min():.4f} (complexity={int(df.loc[df['Loss'].idxmin(), 'Complexity'])})")
    print(f"  Loss reduction ratio: {df['Loss'].min() / df['Loss'].iloc[0]:.4%}")
    print("=" * 70)


def main():
    print("=" * 70)
    print(f"PySR Regression Pareto Front Visualization - Fold {FOLD_ID}")
    print("=" * 70)

    print(f"\n[Step 1] Loading hall_of_fame.csv")
    df = load_hall_of_fame()

    print(f"\n[Step 2] Loading fold {FOLD_ID} test metrics")
    test_metrics = load_fold_test_metrics()
    if test_metrics:
        print(f"  R2={test_metrics['R-squared']:.4f}  RMSE={test_metrics['RMSE']:.2f}  "
              f"MAE={test_metrics['MAE']:.2f}")
    else:
        print(f"  [WARN] Test metrics not found, footer will be omitted")

    print_summary(df)

    output = plot_pareto_4panel(df, test_metrics)

    print("\n" + "=" * 70)
    print("SUCCESS: Pareto front plot generated.")
    print("=" * 70)
    print(f"Output: {output}")


if __name__ == '__main__':
    main()
