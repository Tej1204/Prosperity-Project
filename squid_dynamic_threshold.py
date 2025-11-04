from datamodel import OrderDepth, TradingState, Order
from typing import List
import jsonpickle
import math

class Trader:
    def run(self, state: TradingState):
        # --- Decode persistent memory ---
        try:
            memory = jsonpickle.decode(state.traderData)
            if not isinstance(memory, dict):
                memory = {}
        except Exception:
            memory = {}

        # Initialize memory for the dynamic parameter tuning strategy.
        if "SQUID_INK" not in memory:
            memory["SQUID_INK"] = {
                "price_history": [],
                "rolling_window_size": 20,
                "vol_history": []  # Keep track of recent std dev values.
            }
        sq_mem = memory["SQUID_INK"]

        result = {}
        orders: List[Order] = []

        # Process only SQUID_INK.
        for product in state.order_depths:
            if product != "SQUID_INK":
                result[product] = []
                continue

            order_depth: OrderDepth = state.order_depths[product]
            best_bid = max(order_depth.buy_orders.keys()) if order_depth.buy_orders else None
            best_ask = min(order_depth.sell_orders.keys()) if order_depth.sell_orders else None

            # Determine midprice.
            if best_bid is not None and best_ask is not None:
                midprice = (best_bid + best_ask) / 2.0
            elif best_bid is not None:
                midprice = best_bid
            elif best_ask is not None:
                midprice = best_ask
            else:
                midprice = sq_mem["price_history"][-1] if sq_mem["price_history"] else 2000.0

            # Update rolling price history.
            price_history = sq_mem["price_history"]
            price_history.append(midprice)
            if len(price_history) > sq_mem["rolling_window_size"]:
                price_history.pop(0)
            sq_mem["price_history"] = price_history

            if len(price_history) < sq_mem["rolling_window_size"]:
                result[product] = []
                continue

            # Compute moving average and standard deviation.
            avg_price = sum(price_history) / len(price_history)
            variance = sum((p - avg_price) ** 2 for p in price_history) / len(price_history)
            std_dev = math.sqrt(variance)

            # Update volatility history.
            vol_history = sq_mem["vol_history"]
            vol_history.append(std_dev)
            if len(vol_history) > sq_mem["rolling_window_size"]:
                vol_history.pop(0)
            sq_mem["vol_history"] = vol_history
            avg_vol = sum(vol_history) / len(vol_history) if vol_history else std_dev

            # Compute a dynamic k: when current volatility is higher than average, use a larger k.
            base_k = 2.0
            dynamic_k = base_k * (std_dev / avg_vol) if avg_vol != 0 else base_k
            # Optionally, clamp dynamic_k between 1 and 3.
            dynamic_k = max(1.0, min(dynamic_k, 3.0))
            upper_band = avg_price + dynamic_k * std_dev
            lower_band = avg_price - dynamic_k * std_dev

            current_position = state.position.get(product, 0)
            max_position = 50
            trade_size = 10

            # Use the dynamic thresholds for mean reversion signals.
            if midprice > upper_band and current_position >= 0:
                available_sell = max_position - current_position
                if available_sell > 0:
                    qty = min(trade_size, available_sell)
                    price = best_bid if best_bid is not None else midprice
                    orders.append(Order(product, price, -qty))
                    print(f"[DYNAMIC] Shorting {qty} at {price:.2f} (mid={midprice:.2f}, avg={avg_price:.2f}, k={dynamic_k:.2f})")
            elif midprice < lower_band and current_position <= 0:
                available_buy = max_position - current_position
                if available_buy > 0:
                    qty = min(trade_size, available_buy)
                    price = best_ask if best_ask is not None else midprice
                    orders.append(Order(product, price, qty))
                    print(f"[DYNAMIC] Buying {qty} at {price:.2f} (mid={midprice:.2f}, avg={avg_price:.2f}, k={dynamic_k:.2f})")

            # Exit conditions remain the same.
            if current_position > 0 and midprice < avg_price:
                price = best_bid if best_bid is not None else midprice
                orders.append(Order(product, price, -current_position))
                print(f"[DYNAMIC] Exiting long of {current_position} at {price:.2f} (avg={avg_price:.2f})")
            if current_position < 0 and midprice > avg_price:
                price = best_ask if best_ask is not None else midprice
                orders.append(Order(product, price, -current_position))
                print(f"[DYNAMIC] Covering short of {current_position} at {price:.2f} (avg={avg_price:.2f})")

            total_order_qty = sum(o.quantity for o in orders)
            if abs(current_position + total_order_qty) > max_position:
                print("[DYNAMIC] Order size exceeds limit. Cancelling orders.")
                orders = []

            result[product] = orders

        traderData = jsonpickle.encode(memory)
        conversions = 0
        return result, conversions, traderData
