#!/usr/bin/env python3

import pandas as pd
import numpy as np

def analyze_trades():
    # 1) Read in your CSV files
    df0 = pd.read_csv("prices_round_3_day_0.csv", sep=';')
    df1 = pd.read_csv("prices_round_3_day_1.csv", sep=';')
    df2 = pd.read_csv("prices_round_3_day_2.csv", sep=';')

    # 2) Concatenate them into a single DataFrame
    df = pd.concat([df0, df1, df2], ignore_index=True)

    print(df.columns)

    # If your timestamp is numeric (e.g. ms since epoch), you can convert to datetime
    # Uncomment or adapt if needed:
    # df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', origin='unix')

    # Sort by time (optional but good practice)

    # 3) Basic descriptive stats (mean, std, count) for each product
    product_stats = df.groupby("product")["mid_price"].agg(["mean", "std", "count"])
    print("=== Basic Stats by Product ===")
    print(product_stats)
    print()

    # 4) Pivot to have one row per timestamp, columns for each product's mid_price
    pivoted = df.pivot_table(index="timestamp", columns="product", values="mid_price", aggfunc="mean")


    # 5) Compute synthetic basket prices
    # PICNIC_BASKET1 = 6 CROISSANTS + 3 JAMS + 1 DJEMBES
    pivoted["synthetic_basket1"] = (
        6 * pivoted["CROISSANTS"] 
        + 3 * pivoted["JAMS"] 
        + 1 * pivoted["DJEMBES"]
    )
    pivoted["basket1_spread"] = pivoted["PICNIC_BASKET1"] - pivoted["synthetic_basket1"]

    # PICNIC_BASKET2 = 4 CROISSANTS + 2 JAMS
    pivoted["synthetic_basket2"] = (
        4 * pivoted["CROISSANTS"] 
        + 2 * pivoted["JAMS"]
    )
    pivoted["basket2_spread"] = pivoted["PICNIC_BASKET2"] - pivoted["synthetic_basket2"]

    # 6) Drop any rows missing basket or product data
    pivoted.dropna(subset=["basket1_spread","basket2_spread"], inplace=True)

    # 7) Gather summary statistics on the spreads
    spread_stats = pivoted[["basket1_spread", "basket2_spread"]].agg(["mean", "std", "count"])
    print("=== Basket Spread Stats ===")
    print(spread_stats)
    print()

    # 8) Optionally, you can save the pivoted data back to a CSV for further analysis:
    # pivoted.to_csv("prices_with_spreads.csv", index=True)

analyze_trades()
