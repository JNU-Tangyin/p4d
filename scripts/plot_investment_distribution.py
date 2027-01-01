# -*- coding: utf-8 -*-
"""
Stacked bar chart for investment decision distribution.

Reads the augmented classification dataset (710 samples) and produces a
publication-grade stacked bar chart in the spirit of ggpubr::theme_pubr().

Output: figures/investment_decision_distribution.png  (12 x 8 inches, dpi=300)
"""

import os
import pathlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import FancyBboxPatch

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / 'results' / 'temp_augmented_data_classification.xlsx'
OUT_PATH = PROJECT_ROOT / 'figures' / 'investment_decision_distribution.png'
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# Load augmented data and pick columns by index (avoid non-ASCII literals)
# ------------------------------------------------------------------
df = pd.read_excel(DATA_PATH)
TARGET_COL = df.columns[26]   # 1 = Invest, 0 = Not Invest
PROFIT_COL = df.columns[18]   # expected profit (10K CNY)

df['Decision'] = np.where(df[TARGET_COL] == 1, 'Invest', 'Not Invest')

# ------------------------------------------------------------------
# Profit bins
# ------------------------------------------------------------------
BINS = [0, 1000, 1500, 2000, 2500, 3000, 4000]
LABELS = ['[0, 1000)', '[1000, 1500)', '[1500, 2000)',
          '[2000, 2500)', '[2500, 3000)', '[3000, 4000)']
df['ProfitBin'] = pd.cut(df[PROFIT_COL], bins=BINS, labels=LABELS,
                         right=False, include_lowest=True)

count_df = (df.groupby(['ProfitBin', 'Decision'], observed=False)
              .size().unstack(fill_value=0))
for col in ['Invest', 'Not Invest']:
    if col not in count_df.columns:
        count_df[col] = 0
count_df = count_df[['Invest', 'Not Invest']]   # Invest first -> bottom of stack
total_per_bin = count_df.sum(axis=1)

invest_vals = count_df['Invest'].values.astype(int)
not_invest_vals = count_df['Not Invest'].values.astype(int)
totals = total_per_bin.values.astype(int)

# ------------------------------------------------------------------
# Publication-grade style (theme_pubr flavour)
# ------------------------------------------------------------------
COLOR_INVEST = '#6ed3ca'
COLOR_NOT_INVEST = '#ff7f83'
COLOR_BOX_BG = '#FFF8DC'   # beige
COLOR_BOX_EDGE = '#444444'
COLOR_GRID = '#D9D9D9'

rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
    'mathtext.fontset': 'dejavuserif',
    'axes.titlesize': 17,
    'axes.titleweight': 'bold',
    'axes.labelsize': 13,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'axes.unicode_minus': False,
})

fig, ax = plt.subplots(figsize=(12, 8))

x = np.arange(len(LABELS))
width = 0.62

# Stacked bars (Invest on bottom, Not Invest on top)
ax.bar(x, invest_vals, width, label='Invest', color=COLOR_INVEST,
       edgecolor='white', linewidth=0.8, zorder=3)
ax.bar(x, not_invest_vals, width, bottom=invest_vals, label='Not Invest',
       color=COLOR_NOT_INVEST, edgecolor='white', linewidth=0.8, zorder=3)

# ------------------------------------------------------------------
# In-bar numeric labels (white, bold, centered in each segment)
# Skip Not Invest label when its count is 0
# ------------------------------------------------------------------
ymax_data = max(totals.max(), 1)
label_offset = ymax_data * 0.012

for i in range(len(LABELS)):
    inv = invest_vals[i]
    not_inv = not_invest_vals[i]

    # Invest label
    if inv > 0:
        ax.text(x[i], inv / 2, str(inv),
                ha='center', va='center',
                color='white', fontsize=11, fontweight='bold')

    # Not Invest label (skip if zero)
    if not_inv > 0:
        ax.text(x[i], inv + not_inv / 2, str(not_inv),
                ha='center', va='center',
                color='white', fontsize=11, fontweight='bold')

    # Total above the bar
    y_top = inv + not_inv
    ax.text(x[i], y_top + label_offset, f'n={int(totals[i])}',
            ha='center', va='bottom',
            color='black', fontsize=11, fontweight='bold')

# ------------------------------------------------------------------
# Axes, title, grid, despine
# ------------------------------------------------------------------
ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.set_xlabel('Profit Range (10K CNY)')
ax.set_ylabel('Number of Projects')
ax.set_title('Investment Decision Distribution Across Profit Ranges', pad=14)

ax.set_ylim(0, ymax_data * 1.18)

# Only horizontal grid lines, light gray
ax.yaxis.grid(True, linestyle='-', color=COLOR_GRID, linewidth=0.7, zorder=0)
ax.xaxis.grid(False)
ax.set_axisbelow(True)

# Despine: keep only left and bottom
for side in ['top', 'right']:
    ax.spines[side].set_visible(False)
for side in ['left', 'bottom']:
    ax.spines[side].set_linewidth(1.0)
    ax.spines[side].set_color('#222222')

ax.tick_params(axis='both', which='both', length=4, width=0.8, color='#222222')

# ------------------------------------------------------------------
# Legend (top-left, inside axes)
# ------------------------------------------------------------------
legend = ax.legend(loc='upper left', bbox_to_anchor=(0.005, 0.99),
                   frameon=True, fancybox=False, edgecolor='#888888',
                   facecolor='white', framealpha=0.96,
                   title=None, ncol=1)
legend.get_frame().set_linewidth(0.8)

# ------------------------------------------------------------------
# Beige summary box (top-right, inside axes)
# ------------------------------------------------------------------
total_n = int(totals.sum())
total_inv = int(invest_vals.sum())
total_not_inv = int(not_invest_vals.sum())
box_text = (f'Total Projects: {total_n}\n'
            f'Invest: {total_inv}\n'
            f'Not Invest: {total_not_inv}')

ax.text(0.995, 0.97, box_text,
        transform=ax.transAxes,
        fontsize=11.5, fontweight='bold',
        ha='right', va='top', family='serif', linespacing=1.6,
        bbox=dict(boxstyle='round,pad=0.55',
                  facecolor=COLOR_BOX_BG,
                  edgecolor=COLOR_BOX_EDGE,
                  linewidth=0.9, joinstyle='round'))

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)

print(f'[OK] Saved figure: {OUT_PATH}')
print(f'     Total samples: {total_n} (Invest={total_inv}, Not Invest={total_not_inv})')
print(f'     Per-bin totals: {list(totals)}')
