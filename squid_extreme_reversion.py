from datamodel import OrderDepth, TradingState, Order
from typing import List
import jsonpickle

class Trader:
    def run(self, state: TradingState):
        # --- Decode persistent memory ---
        try:
            memory = jsonpickle.decode(state.traderData)
            if not isinstance(memory, dict):
                memory = {}
        except Exception:
            memory = {}

        # Initialize memory section for SQUID_INK if it doesn't exist.
        if "SQUID_INK" not in memory:
            memory["SQUID_INK"] = {
                "price_history": [],
                "rolling_window_size": 20,
                "extreme_threshold": 0.1  # 10% of the range from the extreme
            }

        result = {}
        orders: List[Order] = []

        # Process only SQUID_INK
        for product in state.order_depths:
            if product != "SQUID_INK":
                result[product] = []
                continue

            sq_mem = memory["SQUID_INK"]
            price_history = sq_mem["price_history"]
            window_size = sq_mem["rolling_window_size"]
            threshold = sq_mem["extreme_threshold"]

            order_depth: OrderDepth = state.order_depths[product]
            best_bid = max(order_depth.buy_orders.keys()) if order_depth.buy_orders else None
            best_ask = min(order_depth.sell_orders.keys()) if order_depth.sell_orders else None

            # Calculate the midprice from available bid/ask data.
            if best_bid is not None and best_ask is not None:
                midprice = (best_bid + best_ask) / 2.0
            elif best_bid is not None:
                midprice = best_bid
            elif best_ask is not None:
                midprice = best_ask
            else:
                # If no orders are available, fallback to the last price or a default.
                midprice = price_history[-1] if price_history else 2000.0

            # Update our rolling price history.
            price_history.append(midprice)
            if len(price_history) > window_size:
                price_history.pop(0)
            sq_mem["price_history"] = price_history

            # Only proceed if we have enough historical data.
            if len(price_history) < window_size:
                result[product] = []
                continue

            # Determine recent extremes from the rolling window.
            recent_max = max(price_history)
            recent_min = min(price_history)
            price_range = recent_max - recent_min if recent_max != recent_min else 1.0

            # Calculate the mid-range.
            mid_range = (recent_max + recent_min) / 2.0

            current_position = state.position.get(product, 0)
            max_position = 50
            trade_size = 10

            # -----------------------------
            # 1) Trading Signals: Extreme Reversion
            # -----------------------------
            # Signal for a short trade if the midprice is close to the recent high.
            if (recent_max - midprice) <= threshold * price_range:
                # Only initiate new shorts if we are not already short.
                if current_position >= 0:
                    available_sell = max_position - current_position
                    if available_sell > 0:
                        order_qty = min(trade_size, available_sell)
                        sell_price = best_bid if best_bid is not None else midprice
                        orders.append(Order(product, sell_price, -order_qty))
                        print(f"[SQUID_INK] ExtremumReversion: Shorting {order_qty} at {sell_price} (mid={midprice:.2f}, recent_max={recent_max:.2f})")
            # Signal for a long trade if the midprice is close to the recent low.
            elif (midprice - recent_min) <= threshold * price_range:
                # Only initiate new longs if we are not already long.
                if current_position <= 0:
                    available_buy = max_position - current_position
                    if available_buy > 0:
                        order_qty = min(trade_size, available_buy)
                        buy_price = best_ask if best_ask is not None else midprice
                        orders.append(Order(product, buy_price, order_qty))
                        print(f"[SQUID_INK] ExtremumReversion: Buying {order_qty} at {buy_price} (mid={midprice:.2f}, recent_min={recent_min:.2f})")

            # -----------------------------
            # 2) Exit Conditions: Reversion to Mid-Range
            # -----------------------------
            # If we have an open long and price reverts above the mid-range, exit the position.
            if current_position > 0 and midprice > mid_range:
                close_price = best_bid if best_bid is not None else midprice
                orders.append(Order(product, close_price, -current_position))
                print(f"[SQUID_INK] ExtremumReversion: Exiting long position of {current_position} at {close_price} (mid_range={mid_range:.2f})")
            # If we have an open short and price reverts below the mid-range, exit the position.
            if current_position < 0 and midprice < mid_range:
                close_price = best_ask if best_ask is not None else midprice
                orders.append(Order(product, close_price, -current_position))
                print(f"[SQUID_INK] ExtremumReversion: Covering short position of {current_position} at {close_price} (mid_range={mid_range:.2f})")

            # Final risk management: ensure orders do not exceed position limits.
            total_order_qty = sum(o.quantity for o in orders)
            if abs(current_position + total_order_qty) > max_position:
                print("[SQUID_INK] Order size would breach position limit. Cancelling orders.")
                orders = []

            result[product] = orders

        # Encode persistent memory and finish.
        traderData = jsonpickle.encode(memory)
        conversions = 0
        return result, conversions, traderData
