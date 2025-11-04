import numpy as np
from datamodel import Order, OrderDepth, TradingState
from math import log, sqrt, exp
from statistics import NormalDist
import jsonpickle

# --- Helper Functions ---
def get_mid_price(depth: OrderDepth):
    if depth.buy_orders and depth.sell_orders:
        best_bid = max(depth.buy_orders.keys())
        best_ask = min(depth.sell_orders.keys())
        return (best_bid + best_ask) / 2.0
    return None

# --- Black-Scholes helper functions ---
class BlackScholes:
    @staticmethod
    def delta(spot, strike, time_to_expiry, volatility):
        if spot <= 0 or strike <= 0 or time_to_expiry <= 0 or volatility <= 0:
            return 0.0
        try:
            d1 = (log(spot / strike) + 0.5 * volatility ** 2 * time_to_expiry) / (volatility * sqrt(time_to_expiry))
            return NormalDist().cdf(d1)
        except (ValueError, ZeroDivisionError):
            return 0.0

    @staticmethod
    def implied_volatility(call_price, spot, strike, time_to_expiry, max_iterations=200, tolerance=1e-10):
        if call_price <= 0 or spot <= 0 or strike <= 0 or time_to_expiry <= 0:
            return 0.1  # Default IV for invalid inputs
        
        low_vol, high_vol = 0.05, 0.9
        volatility = (low_vol + high_vol) / 2.0
        
        for _ in range(max_iterations):
            try:
                d1 = (log(spot / strike) + 0.5 * volatility ** 2 * time_to_expiry) / (volatility * sqrt(time_to_expiry))
                d2 = d1 - volatility * sqrt(time_to_expiry)
                estimated_price = spot * NormalDist().cdf(d1) - strike * NormalDist().cdf(d2)
                diff = estimated_price - call_price

                if abs(diff) < tolerance:
                    break
                    
                if diff > 0:
                    high_vol = volatility
                else:
                    low_vol = volatility
                    
                volatility = (low_vol + high_vol) / 2.0
            except Exception:
                return 0.1
        return max(0.05, min(0.9, volatility))

# --- Trading strategy ---
class Trader:
    def __init__(self, params=None):
        # Tuning parameters
        if params is None:
            params = {
                "zscore_threshold": 2.0,
                "voucher_limit": 40,
                "order_offset": 0.1,
                "hedge_coefficient": 0.7
            }
        self.params = params
        
        # Define voucher products without the underlying asset
        self.voucher_products = [
            "VOLCANIC_ROCK_VOUCHER_9500",
            "VOLCANIC_ROCK_VOUCHER_9750",
            "VOLCANIC_ROCK_VOUCHER_10000",
            "VOLCANIC_ROCK_VOUCHER_10250",
            "VOLCANIC_ROCK_VOUCHER_10500"
        ]
        # Underlying asset is handled separately
        self.underlying = "VOLCANIC_ROCK"
        # Map vouchers to strikes
        self.strikes = {
            "VOLCANIC_ROCK_VOUCHER_9500": 9500,
            "VOLCANIC_ROCK_VOUCHER_9750": 9750,
            "VOLCANIC_ROCK_VOUCHER_10000": 10000,
            "VOLCANIC_ROCK_VOUCHER_10250": 10250,
            "VOLCANIC_ROCK_VOUCHER_10500": 10500,
        }

    def run(self, state: TradingState):
        # Initialize result container for orders for all products
        result = {}
        for product in state.order_depths:
            result[product] = []
        # Ensure underlying is included
        if self.underlying not in result:
            result[self.underlying] = []

        # Robust memory initialization similar to bs+dh2.py style
        if not hasattr(state, 'traderData') or state.traderData == "":
            memory = {"iv_history": {p: [] for p in self.voucher_products}}
        else:
            try:
                memory = jsonpickle.decode(state.traderData)
                if not isinstance(memory, dict) or "iv_history" not in memory:
                    memory = {"iv_history": {p: [] for p in self.voucher_products}}
            except Exception:
                memory = {"iv_history": {p: [] for p in self.voucher_products}}

        # Set constants for history window and minimum history length
        WINDOW_LENGTH = 30
        MIN_HISTORY = 10
        
        # Compute underlying mid-price
        if self.underlying in state.order_depths:
            underlying_mid = get_mid_price(state.order_depths[self.underlying])
        else:
            underlying_mid = None
        if underlying_mid is None:
            trader_data = jsonpickle.encode(memory)
            return result, 0, trader_data

        time_to_expiry = 7 / 250.0

        # Process each voucher product
        for voucher in self.voucher_products:
            if voucher not in state.order_depths:
                continue
            depth = state.order_depths[voucher]
            coupon_mid = get_mid_price(depth)
            if coupon_mid is None:
                continue
            strike = self.strikes[voucher]
            
            current_iv = BlackScholes.implied_volatility(coupon_mid, underlying_mid, strike, time_to_expiry)
            history = memory["iv_history"].get(voucher, [])
            history.append(current_iv)
            if len(history) > WINDOW_LENGTH:
                history.pop(0)
            memory["iv_history"][voucher] = history

            zscore = 0
            if len(history) >= MIN_HISTORY:
                hist_mean = np.mean(history)
                hist_std = np.std(history)
                if hist_std > 1e-6:
                    zscore = (current_iv - hist_mean) / hist_std

            THRESHOLD = self.params.get("zscore_threshold", 2.0)
            target_position = 0
            if zscore > THRESHOLD:
                target_position = -self.get_voucher_limit(voucher)
            elif zscore < -THRESHOLD:
                target_position = self.get_voucher_limit(voucher)
            
            current_pos = state.position.get(voucher, 0)
            position_diff = target_position - current_pos
            
            order_offset = self.params.get("order_offset", 0.0)
            if position_diff > 0 and depth.sell_orders:
                best_ask = min(depth.sell_orders.keys())
                adjusted_price = round(best_ask - order_offset, 1)
                trade_qty = int(min(position_diff, -depth.sell_orders[best_ask]))
                if trade_qty > 0:
                    result[voucher].append(Order(voucher, adjusted_price, trade_qty))
            elif position_diff < 0 and depth.buy_orders:
                best_bid = max(depth.buy_orders.keys())
                adjusted_price = round(best_bid + order_offset, 1)
                trade_qty = int(min(-position_diff, depth.buy_orders[best_bid]))
                if trade_qty > 0:
                    result[voucher].append(Order(voucher, adjusted_price, -trade_qty))

        # Delta Hedging for the underlying asset
        total_delta_exposure = 0
        for voucher in self.voucher_products:
            pos = state.position.get(voucher, 0)
            if pos == 0:
                continue
            strike = self.strikes[voucher]
            if memory["iv_history"][voucher]:
                current_iv = memory["iv_history"][voucher][-1]
                delta = BlackScholes.delta(underlying_mid, strike, time_to_expiry, current_iv)
                total_delta_exposure += delta * pos
        
        underlying_pos = state.position.get(self.underlying, 0)
        hedge_target = -round(self.params.get("hedge_coefficient", 0.7) * total_delta_exposure)
        hedge_diff = hedge_target - underlying_pos
        
        if abs(hedge_diff) > 1 and self.underlying in state.order_depths:
            depth = state.order_depths[self.underlying]
            if hedge_diff > 0 and depth.sell_orders:
                best_ask = min(depth.sell_orders.keys())
                adjusted_price = round(best_ask - self.params.get("order_offset", 0.0), 1)
                trade_qty = int(min(hedge_diff, -depth.sell_orders[best_ask]))
                if trade_qty > 0:
                    result[self.underlying].append(Order(self.underlying, adjusted_price, trade_qty))
            elif hedge_diff < 0 and depth.buy_orders:
                best_bid = max(depth.buy_orders.keys())
                adjusted_price = round(best_bid + self.params.get("order_offset", 0.0), 1)
                trade_qty = int(min(-hedge_diff, depth.buy_orders[best_bid]))
                if trade_qty > 0:
                    result[self.underlying].append(Order(self.underlying, adjusted_price, -trade_qty))
        
        # Ensure every product in state.order_depths has an entry in result
        for product in state.order_depths:
            if product not in result:
                result[product] = []
        
        trader_data = jsonpickle.encode(memory)
        conversions = 0
        return result, conversions, trader_data

    def get_voucher_limit(self, voucher: str) -> int:
        return self.params.get("voucher_limit", 40)
        
