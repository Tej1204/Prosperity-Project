#!/usr/bin/env python3
"""
match_products_auto.py

Self‑contained script: place your processed tick data files at the default paths below,
edit the CONFIG section if needed, then simply run this script (e.g. click Run).
It will compute top correlations, save `correlations.csv`, and output plots to `plots/`.

Requirements: pandas, numpy, matplotlib
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from itertools import product

# === CONFIGURATION ===
# Paths to your processed 2024 and 2025 data (CSV or Parquet)
SEASON_A_PATH = 'prices_round_3_day_2.csv'
SEASON_B_PATH = '2024_r3_day_2.csv'

# Known product mappings (OLD_NAME -> NEW_NAME)
KNOWN_MAPPINGS = {
    'STARFRUIT': 'KELP',
    'COCONUTS': 'VOLCANIC_ROCK',
}

# How many top correlated pairs to display and plot
TOP_N = 10

# Output files
CORR_CSV = 'correlations.csv'
PLOTS_DIR = 'plots'


def load_season(path):
    """Load Parquet or CSV into a DataFrame"""
    if path.endswith('.parquet'):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, sep=";")
    # Normalize column names for consistency
    df.columns = df.columns.str.lower().str.strip()
    return df


def compute_returns(df):
    """Determine mid-price column and compute returns per product"""
    df = df.copy()
    # Identify bid/ask columns (lowercase)
    bid_candidates = ['best_bid', 'bid_price_1', 'bid1_price', 'bid_price_1']
    ask_candidates = ['best_ask', 'ask_price_1', 'ask1_price', 'ask_price_1']

    print('Available columns:', list(df.columns))  # debug
    bid_col = next((c for c in bid_candidates if c in df.columns), None)
    ask_col = next((c for c in ask_candidates if c in df.columns), None)
    if not bid_col or not ask_col:
        raise KeyError(
            f"No bid/ask columns found. Searched {bid_candidates} & {ask_candidates}.\n"+
            f"Found columns: {list(df.columns)}"
        )
    # Compute mid-price
    df['mid'] = (df[bid_col] + df[ask_col]) / 2
    # Pivot to time x product matrix
    piv = df.pivot(index='timestamp', columns='product', values='mid')
    # Compute returns
    returns = piv.pct_change().dropna(how='all')
    return piv, returns


def find_correlations(ret_a, ret_b, known):
    """Compute Pearson corr for all unmatched pairs, return sorted list"""
    results = []
    for pa, pb in product(ret_a.columns, ret_b.columns):
        if pa in known and known[pa] == pb:
            continue
        if pb in known.values():
            continue
        idx = ret_a[pa].dropna().index.intersection(ret_b[pb].dropna().index)
        if len(idx) < 10:
            continue
        r = ret_a.loc[idx, pa].corr(ret_b.loc[idx, pb])
        results.append((pa, pb, r))
    results.sort(key=lambda x: abs(x[2]), reverse=True)
    return results


def plot_overlay_known(piv_a, piv_b, known):
    """Overlay normalized prices for known mappings"""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    for old, new in known.items():
        key_a, key_b = old.lower(), new.lower()
        if key_a not in piv_a.columns or key_b not in piv_b.columns:
            print(f"Warning: {old} or {new} not found, skipping.")
            continue
        x_a = piv_a[key_a] / piv_a[key_a].iloc[0]
        x_b = piv_b[key_b] / piv_b[key_b].iloc[0]
        plt.figure()
        plt.plot(x_a.index, x_a, label=f"2024:{old}")
        plt.plot(x_b.index, x_b, label=f"2025:{new}")
        plt.title(f"Known overlay: {old} vs {new}")
        plt.xlabel('timestamp')
        plt.ylabel('normalized mid-price')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f"overlay_known_{old}_{new}.png"))
        plt.close()


def plot_overlay_pair(piv_a, piv_b, pair):
    """Overlay normalized prices for a correlated pair"""
    pa, pb, r = pair
    key_a, key_b = pa, pb
    if key_a not in piv_a.columns or key_b not in piv_b.columns:
        return
    x_a = piv_a[key_a] / piv_a[key_a].iloc[0]
    x_b = piv_b[key_b] / piv_b[key_b].iloc[0]
    plt.figure()
    plt.plot(x_a.index, x_a, label=f"2024:{pa}")
    plt.plot(x_b.index, x_b, label=f"2025:{pb}")
    plt.title(f"Overlay: {pa} vs {pb} (corr={r:.3f})")
    plt.xlabel('timestamp')
    plt.ylabel('normalized mid-price')
    plt.legend()
    plt.tight_layout()
    fname = f"overlay_pair_{pa}_{pb}.png".replace('/','_')
    plt.savefig(os.path.join(PLOTS_DIR, fname))
    plt.close()


def plot_scatter(ret_a, ret_b, pair):
    """Scatter plot of returns for a pair"""
    pa, pb, r = pair
    idx = ret_a[pa].dropna().index.intersection(ret_b[pb].dropna().index)
    x = ret_a.loc[idx, pa]
    y = ret_b.loc[idx, pb]
    plt.figure()
    plt.scatter(x, y, alpha=0.3)
    plt.title(f"Scatter: {pa} vs {pb} (corr={r:.3f})")
    plt.xlabel(f"{pa} return")
    plt.ylabel(f"{pb} return")
    plt.tight_layout()
    fname = f"scatter_{pa}_{pb}.png".replace('/','_')
    plt.savefig(os.path.join(PLOTS_DIR, fname))
    plt.close()


def main():
    print("Loading season A from:", SEASON_A_PATH)
    df_a = load_season(SEASON_A_PATH)
    print("Loading season B from:", SEASON_B_PATH)
    df_b = load_season(SEASON_B_PATH)

    print("Computing returns...")
    piv_a, ret_a = compute_returns(df_a)
    piv_b, ret_b = compute_returns(df_b)

    print("Finding correlations...")
    corr_list = find_correlations(ret_a, ret_b, KNOWN_MAPPINGS)
    corr_df = pd.DataFrame(corr_list, columns=['prod_a','prod_b','corr'])
    corr_df.to_csv(CORR_CSV, index=False)
    print(f"Top {TOP_N} correlated pairs:")
    print(corr_df.head(TOP_N).to_string(index=False))

    print("Plotting known overlays...")
    plot_overlay_known(piv_a, piv_b, KNOWN_MAPPINGS)

    print(f"Plotting overlays for top {TOP_N} pairs...")
    for pair in corr_list[:TOP_N]:
        plot_overlay_pair(piv_a, piv_b, pair)

    print(f"Plotting scatter for top {TOP_N} pairs...")
    for pair in corr_list[:TOP_N]:
        plot_scatter(ret_a, ret_b, pair)

    print("Done. See", CORR_CSV, "and plots in", PLOTS_DIR)

if __name__ == '__main__':
    main()
