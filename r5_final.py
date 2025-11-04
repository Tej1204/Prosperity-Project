from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict
import jsonpickle, math, numpy as np

# === Helper functions ===

def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x/math.sqrt(2)))

def norm_pdf(x: float) -> float:
    return math.exp(-0.5*x*x)/math.sqrt(2*math.pi)

def bs_call_price(S: float, K: float, T: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K)
    d1 = (math.log(S/K) + 0.5*sigma*sigma*T) / (sigma*math.sqrt(T))
    d2 = d1 - sigma*math.sqrt(T)
    return S*norm_cdf(d1) - K*norm_cdf(d2)

def implied_volatility(S: float, K: float, T: float, market_price: float,
                       tol: float = 1e-6, max_iter: int = 100) -> float:
    sigma = 0.2
    if T <= 0:
        return sigma
    for _ in range(max_iter):
        price = bs_call_price(S, K, T, sigma)
        diff = price - market_price
        if abs(diff) < tol:
            return sigma
        try:
            d1 = (math.log(S/K) + 0.5*sigma*sigma*T) / (sigma*math.sqrt(T))
            vega = S * math.sqrt(T) * norm_pdf(d1)
            sigma -= diff / vega
        except ZeroDivisionError:
            break
    return max(0.0, sigma)

def simple_mid_price(depth: OrderDepth) -> float:
    if depth.buy_orders and depth.sell_orders:
        return (max(depth.buy_orders.keys()) + min(depth.sell_orders.keys())) / 2.0
    if depth.buy_orders:
        return max(depth.buy_orders.keys())
    if depth.sell_orders:
        return min(depth.sell_orders.keys())
    return None

# === Position limits ===
POS_LIMITS = {
    "SQUID_INK": 50,
    "RAINFOREST_RESIN": 50,
    "KELP": 50,
    "CROISSANTS": 250,
    "JAMS": 350,
    "DJEMBES": 60,
    "PICNIC_BASKET1": 60,
    "PICNIC_BASKET2": 100,
    "VOLCANIC_ROCK": 300,
    "VOLCANIC_ROCK_VOUCHER_9500": 100,
    "VOLCANIC_ROCK_VOUCHER_9750": 100,
    "VOLCANIC_ROCK_VOUCHER_10000": 100,
    "VOLCANIC_ROCK_VOUCHER_10250": 100,
    "VOLCANIC_ROCK_VOUCHER_10500": 100
}

class Trader:
    def run(self, state: TradingState):
        # --- Decode persistent memory ---
        try:
            memory = jsonpickle.decode(state.traderData)
            if not isinstance(memory, dict):
                memory = {}
        except Exception:
            memory = {}

        # Separate memory for each module
        squid_mem = memory.setdefault("SQUID_INK_MEM", {"price_history": [], "avg_entry_price": None, "signal_count": 0})
        resin_mem = memory.setdefault("RAINFOREST_MEM", {})
        basket_mem = memory.setdefault("BASKET_MEM", {})
        options_mem = memory.setdefault("OPTIONS_MEM", {"last_signal": {}})
        kelp_mem = memory.setdefault("KELP_MEM", {"last_price": None})
        tick = memory.setdefault("tick_count", 0) + 1
        memory["tick_count"] = tick

        # Define gating thresholds (shortened to cut late losses)
        basket_gate = tick < 6000      # baskets only in first 6k ticks
        options_gate = tick < 4000     # options only in first 4k ticks
        mm_gate = tick < 2000          # market making only in first 2k ticks

        result: Dict[str, List[Order]] = {}

        # === 1. SQUID_INK mean-reversion ===
        if "SQUID_INK" in state.order_depths:
            d = state.order_depths["SQUID_INK"]
            bb = max(d.buy_orders.keys()) if d.buy_orders else None
            ba = min(d.sell_orders.keys()) if d.sell_orders else None
            mid = (bb + ba)/2.0 if bb and ba else (squid_mem["price_history"][-1] if squid_mem["price_history"] else 0.0)
            squid_mem["price_history"].append(mid)
            squid_mem["price_history"] = squid_mem["price_history"][-10:]
            prev = squid_mem["price_history"][-2] if len(squid_mem["price_history"]) >= 2 else mid
            cur = state.position.get("SQUID_INK", 0)
            avg_entry = squid_mem["avg_entry_price"]
            sig = squid_mem["signal_count"]
            sig = sig + 1 if prev and (mid - prev)/prev >= 0.004 else 0
            squid_mem["signal_count"] = sig
            orders_sq = []
            if cur >= 0 and sig >= 2 and cur < POS_LIMITS["SQUID_INK"]:
                qty = min(6, POS_LIMITS["SQUID_INK"] - cur)
                px = int(bb) if bb else int(mid)
                orders_sq.append(Order("SQUID_INK", px, -qty))
                squid_mem["avg_entry_price"] = mid
                squid_mem["signal_count"] = 0
            if cur != 0 and avg_entry is not None:
                if cur > 0 and (mid <= avg_entry * 0.97 or mid >= avg_entry * 1.10):
                    px = int(bb) if bb else int(mid)
                    orders_sq.append(Order("SQUID_INK", px, -cur))
                    squid_mem["avg_entry_price"] = None
                if cur < 0 and (mid >= avg_entry * 1.03 or mid <= avg_entry * 0.90):
                    px = int(ba) if ba else int(mid)
                    orders_sq.append(Order("SQUID_INK", px, -cur))
                    squid_mem["avg_entry_price"] = None
            result["SQUID_INK"] = orders_sq

        # === 2. RAINFOREST_RESIN passive MM (always on) ===
        if "RAINFOREST_RESIN" in state.order_depths:
            d = state.order_depths["RAINFOREST_RESIN"]
            pos = state.position.get("RAINFOREST_RESIN", 0)
            tb = sum(d.buy_orders.values()) if d.buy_orders else 0
            ts = sum(abs(q) for q in d.sell_orders.values()) if d.sell_orders else 0
            imb = (tb - ts) / (tb + ts) if tb + ts else 0
            weights = [0.5, 1.0, 0.5]
            buys = [9997, 9998, 9999]; sells = [10001, 10002, 10003]
            adj_b = [w * (1 - 0.2 * imb) for w in weights]
            adj_s = [w * (1 + 0.2 * imb) for w in weights]
            cap_b = max(0, 50 - pos); cap_s = max(0, 50 + pos)
            alloc_b = [int((w / sum(adj_b)) * cap_b) for w in adj_b]
            alloc_s = [int((w / sum(adj_s)) * cap_s) for w in adj_s]
            orders_r = []
            for lvl, qty in zip(buys, alloc_b):
                if qty > 0:
                    asks = [p for p in d.sell_orders if p <= lvl]
                    px = int(min(asks)) if asks else lvl
                    orders_r.append(Order("RAINFOREST_RESIN", px, qty))
            for lvl, qty in zip(sells, alloc_s):
                if qty > 0:
                    bids = [p for p in d.buy_orders if p >= lvl]
                    px = int(max(bids)) if bids else lvl
                    orders_r.append(Order("RAINFOREST_RESIN", px, -qty))
            result["RAINFOREST_RESIN"] = orders_r

        # === 3. KELP mean-reversion (always on) ===
        if "KELP" in state.order_depths:
            d = state.order_depths["KELP"]
            pos = state.position.get("KELP", 0)
            if d.buy_orders and d.sell_orders:
                ka = min(d.sell_orders); kb = max(d.buy_orders)
                fa = [p for p, q in d.sell_orders.items() if abs(q) >= 15]
                fb = [p for p, q in d.buy_orders.items() if q >= 15]
                ma = (min(fa) + max(fb)) / 2 if fa and fb else (ka + kb) / 2
                last = kelp_mem["last_price"]
                fair = ma + ma * ((ma - last) / last) * -0.229 if last else ma
                kelp_mem["last_price"] = ma
                orders_k = []
                if ka <= fair - 0.5:
                    qty = min(-d.sell_orders[ka], POS_LIMITS["KELP"] - pos)
                    if qty > 0:
                        orders_k.append(Order("KELP", ka, qty))
                if kb >= fair + 0.5:
                    qty = min(d.buy_orders[kb], POS_LIMITS["KELP"] + pos)
                    if qty > 0:
                        orders_k.append(Order("KELP", kb, -qty))
                result["KELP"] = orders_k

        # === 4. Basket Arbitrage ===
        if basket_gate:
            comps = ["CROISSANTS", "JAMS", "DJEMBES"]
            baskets = [
                ("PICNIC_BASKET1", {"CROISSANTS":6, "JAMS":3, "DJEMBES":1}, 60),
                ("PICNIC_BASKET2", {"CROISSANTS":4, "JAMS":2}, 100)
            ]
            mids = {p: simple_mid_price(state.order_depths[p]) for p in comps + [b[0] for b in baskets] if p in state.order_depths}
            for nm, comp_d, lim in baskets:
                if nm not in state.order_depths or any(c not in mids for c in comp_d):
                    continue
                fair = sum(comp_d[c] * mids[c] for c in comp_d)
                bm = simple_mid_price(state.order_depths[nm])
                diff = fair - bm if bm else 0
                th = max(fair * 0.002, 200)  # further tighten arbitrage margin
                pos = state.position.get(nm, 0)
                ords = []
                if diff >= th and pos < lim:
                    sz = min(6, lim - pos)
                    px = int(min(state.order_depths[nm].sell_orders))
                    ords.append(Order(nm, px, sz))
                    for c, m in comp_d.items():
                        pb = max(state.order_depths[c].buy_orders)
                        ords.append(Order(c, pb, -sz * m))
                if -diff >= th and pos > -lim:
                    sz = min(6, lim + pos)
                    px = int(max(state.order_depths[nm].buy_orders))
                    ords.append(Order(nm, px, -sz))
                    for c, m in comp_d.items():
                        pa = min(state.order_depths[c].sell_orders)
                        ords.append(Order(c, pa, sz * m))
                result.setdefault(nm, ords)

        # === 5. Options Mispricing ===
        if options_gate:
            und = "VOLCANIC_ROCK"; TTE = 5.0
            strikes = {p: int(p.split('_')[-1]) for p in POS_LIMITS if p.startswith("VOLCANIC_ROCK_VOUCHER_")}
            S = simple_mid_price(state.order_depths.get(und, OrderDepth()))
            if S:
                data = []
                for v, K in strikes.items():
                    mv = simple_mid_price(state.order_depths.get(v, OrderDepth()))
                    if mv:
                        iv = implied_volatility(S, K, TTE, mv)
                        data.append((v, math.log(K/S) / math.sqrt(TTE), iv, mv))
                if len(data) >= 3:
                    m_arr = np.array([d[1] for d in data]); iv_arr = np.array([d[2] for d in data])
                    a, b, c = np.polyfit(m_arr, iv_arr, 2)
                    eps = max(0.001, np.std(iv_arr))  # tighter
                    new_sig = {}
                    for v, mval, ivact, mv in data:
                        pred = a*mval*mval + b*mval + c
                        delta = ivact - pred
                        sig = "sell" if delta > eps else "buy" if delta < -eps else "none"
                        new_sig[v] = sig
                        if sig == options_mem["last_signal"].get(v):
                            qty = max(1, min(int(round(20 * abs(delta) / eps)), 80))  # reduce options size
                            dep = state.order_depths[v]
                            if sig == "sell" and dep.buy_orders:
                                px = max(dep.buy_orders)
                                result.setdefault(v, []).append(Order(v, px, -min(dep.buy_orders[px], qty)))
                            if sig == "buy" and dep.sell_orders:
                                px = min(dep.sell_orders)
                                result.setdefault(v, []).append(Order(v, px, min(abs(dep.sell_orders[px]), qty)))
                    options_mem["last_signal"] = new_sig

        # === 6. Market Making ===
        if mm_gate:
            und = "VOLCANIC_ROCK"
            S = simple_mid_price(state.order_depths.get(und, OrderDepth()))
            if S:
                result.setdefault(und, []).extend([Order(und, int(S-4), 20), Order(und, int(S+4), -20)])  # reduce MM size
                for v in [p for p in POS_LIMITS if p.startswith("VOLCANIC_ROCK_VOUCHER_")]:
                    mv = simple_mid_price(state.order_depths.get(v, OrderDepth()))
                    if mv:
                        result.setdefault(v, []).extend([Order(v, int(mv-3), 15), Order(v, int(mv+3), -15)])

        # Ensure all products are present
        for p in state.order_depths:
            result.setdefault(p, [])

        traderData = jsonpickle.encode(memory)
        return result, 0, traderData
