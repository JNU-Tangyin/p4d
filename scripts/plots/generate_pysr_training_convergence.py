#!/usr/bin/env python3
"""
PySR Regression Training Convergence Visualization
Based on per-generation history recorded by run_regression_fold5_with_history.py.

Replaces PhySO-style training-convergence curves with PySR's actual
per-generation state (loss, R2, complexity) tracked via warm_start loop.
"""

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
HISTORY_CSV = (
    PROJECT_ROOT
    / 'results/investment_decision/regression_cv/regression_fold5_training_history.csv'
)
OUTPUT_DIR = pathlib.Path(IMAGE_PATHS.get('pysr_pca_analysis', PROJECT_ROOT / 'figures/pysr'))


def load_history():
    """Load per-generation training history."""
    if not HISTORY_CSV.exists():
        raise FileNotFoundError(
            f"History CSV not found: {HISTORY_CSV}\n"
            f"Run first: python scripts/run_regression_fold5_with_history.py"
        )
    df = pd.read_csv(HISTORY_CSV)
    print(f"  Loaded {len(df)} generations from: {HISTORY_CSV}")
    print(f"  Final test R2: {df['test_r2'].iloc[-1]:.4f}")
    print(f"  Final best loss: {df['best_loss'].iloc[-1]:.2f}")
    return df


def plot_training_convergence(df):
    """Plot 4-panel training convergence."""
    print("\n[Step] Generating 4-panel training convergence plot")

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle(
        f'PySR Regression: Training Convergence Analysis (Fold {FOLD_ID})',
        fontsize=16, fontweight='bold', y=0.995
    )

    gen = df['generation'].values

    # ========== Panel 1: R2 Convergence ==========
    ax1 = axes[0, 0]
    ax1.plot(gen, df['test_r2'], 'b-', linewidth=2.5, label='Test R2',
             marker='o', markersize=4, alpha=0.8)
    ax1.plot(gen, df['train_r2'], 'r-', linewidth=2.5, label='Train R2',
             marker='s', markersize=4, alpha=0.8)
    ax1.fill_between(gen, df['test_r2'], df['train_r2'],
                     where=df['train_r2'] >= df['test_r2'],
                     color='gray', alpha=0.15, label='Generalization gap')
    ax1.set_xlabel('Generation', fontsize=12)
    ax1.set_ylabel('R2 Score', fontsize=12)
    ax1.set_title('R2 Convergence', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10, loc='lower right')
    ax1.grid(True, alpha=0.3)

    # ========== Panel 2: Loss Convergence (log) ==========
    ax2 = axes[0, 1]
    ax2.semilogy(gen, df['best_loss'], 'g-', linewidth=2.5,
                 label='Best loss', marker='^', markersize=4)
    ax2.semilogy(gen, df['avg_loss'], 'g--', linewidth=1.5,
                 label='Avg loss', alpha=0.6)
    ax2.semilogy(gen, df['min_loss'], 'b:', linewidth=1.5,
                 label='Min loss', alpha=0.6)
    ax2.set_xlabel('Generation', fontsize=12)
    ax2.set_ylabel('Loss (log scale)', fontsize=12)
    ax2.set_title('Loss Convergence', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10, loc='upper right')
    ax2.grid(True, alpha=0.3, which='both')

    # ========== Panel 3: Complexity Evolution ==========
    ax3 = axes[1, 0]
    ax3.plot(gen, df['max_complexity'], 'purple', linewidth=2.5,
             label='Max complexity', marker='D', markersize=4)
    ax3.plot(gen, df['mean_complexity'], 'orange', linewidth=2.0,
             label='Mean complexity', marker='x', markersize=4, alpha=0.8)
    ax3.fill_between(gen, df['mean_complexity'], df['max_complexity'],
                     color='purple', alpha=0.12)
    ax3.set_xlabel('Generation', fontsize=12)
    ax3.set_ylabel('Expression Complexity', fontsize=12)
    ax3.set_title('Complexity Evolution', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10, loc='lower right')
    ax3.grid(True, alpha=0.3)

    # ========== Panel 4: Pareto Trajectory ==========
    ax4 = axes[1, 1]
    scatter = ax4.scatter(df['max_complexity'], df['best_loss'],
                          c=df['generation'], cmap='viridis',
                          s=80, edgecolors='black', linewidths=0.8)
    # Connect with line to show temporal order
    ax4.plot(df['max_complexity'], df['best_loss'], 'k-', alpha=0.3, linewidth=1)
    ax4.set_yscale('log')
    ax4.set_xlabel('Max Complexity', fontsize=12)
    ax4.set_ylabel('Best Loss (log scale)', fontsize=12)
    ax4.set_title('Pareto Trajectory (colored by generation)',
                  fontsize=13, fontweight='bold')
    cbar = plt.colorbar(scatter, ax=ax4)
    cbar.set_label('Generation', fontsize=11)
    ax4.grid(True, alpha=0.3, which='both')

    # ========== Footer ==========
    final_r2 = df['test_r2'].iloc[-1]
    final_loss = df['best_loss'].iloc[-1]
    elapsed = df['elapsed_sec'].iloc[-1]
    footer = (f"Final test R2={final_r2:.4f}  "
              f"best_loss={final_loss:.1f}  "
              f"elapsed={elapsed:.0f}s  "
              f"(n_generations={len(df)})")
    fig.text(0.5, 0.005, footer, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout(rect=[0, 0.025, 1, 0.97])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / f'PySR_Training_Convergence_Fold{FOLD_ID}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {output_file}")
    plt.close()
    return output_file


def print_summary(df):
    """Print training history summary."""
    print("\n" + "=" * 70)
    print(f"Training History Summary (Fold {FOLD_ID})")
    print("=" * 70)
    print(f"  Generations recorded: {len(df)}")
    print(f"  Total elapsed: {df['elapsed_sec'].iloc[-1]:.1f}s "
          f"({df['elapsed_sec'].iloc[-1] / 60:.1f} min)")
    print(f"  Test R2: initial={df['test_r2'].iloc[0]:.4f} -> "
          f"final={df['test_r2'].iloc[-1]:.4f}")
    print(f"  Best loss: initial={df['best_loss'].iloc[0]:.2f} -> "
          f"final={df['best_loss'].iloc[-1]:.2f}")
    print(f"  Max complexity: initial={df['max_complexity'].iloc[0]} -> "
          f"final={df['max_complexity'].iloc[-1]}")
    print(f"  Final generalization gap (train-test R2): "
          f"{df['train_r2'].iloc[-1] - df['test_r2'].iloc[-1]:.4f}")
    print("=" * 70)


def main():
    print("=" * 70)
    print(f"PySR Regression Training Convergence - Fold {FOLD_ID}")
    print("=" * 70)

    print(f"\n[Step 1] Loading training history")
    df = load_history()

    print_summary(df)

    output = plot_training_convergence(df)

    print("\n" + "=" * 70)
    print("SUCCESS: training convergence plot generated.")
    print("=" * 70)
    print(f"Output: {output}")


if __name__ == '__main__':
    main()
