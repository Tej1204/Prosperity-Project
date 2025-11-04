#!/usr/bin/env python3

import pandas as pd
import numpy as np

def analyze_trades():
    df0 = pd.read_csv("prices_round_3_day_0.csv", sep=';')
    df1 = pd.read_csv("prices_round_3_day_1.csv", sep=';')
    df2 = pd.read_csv("prices_round_3_day_2.csv", sep=';')
    df = pd.concat([df0, df1, df2], ignore_index=True)

    print(df.columns)

    product_stats = df.groupby("product")["mid_price"].agg(["mean", "std", "count"])
    print("=== Basic Stats by Product ===")
    print(product_stats)

    pivoted = df.pivot_table(index="timestamp", columns="product", values="mid_price", aggfunc="mean")

    pivoted["synthetic_basket1"] = (
        6 * pivoted["CROISSANTS"] 
        + 3 * pivoted["JAMS"] 
        + 1 * pivoted["DJEMBES"]
    )
    pivoted["basket1_spread"] = pivoted["PICNIC_BASKET1"] - pivoted["synthetic_basket1"]

    pivoted["synthetic_basket2"] = (
        4 * pivoted["CROISSANTS"] 
        + 2 * pivoted["JAMS"]
    )
    pivoted["basket2_spread"] = pivoted["PICNIC_BASKET2"] - pivoted["synthetic_basket2"]

    pivoted.dropna(subset=["basket1_spread","basket2_spread"], inplace=True)

    spread_stats = pivoted[["basket1_spread", "basket2_spread"]].agg(["mean", "std", "count"])
    print("=== Basket Spread Stats ===")
    print(spread_stats)
    print()

analyze_trades()
