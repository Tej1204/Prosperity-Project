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

        # Initialize memory for SQUID_INK adaptive strategy.
        if "SQUID_INK" not in memory:
            memory["SQUID_INK"] = {
                "price_history": [],
                "rolling_window_size": 20,
            }
        sq_mem = memory["SQUID_INK"]

        result = {}
        orders: List[Order] = []

        # Process only SQUID_INK
        for product in state.order_depths:
            if product != "SQUID_INK":
                result[product] = []
                continue

            order_depth: OrderDepth = state.order_depths[product]
            best_bid = max(order_depth.buy_orders.keys()) if order_depth.buy_orders else None
            best_ask = min(order_depth.sell_orders.keys()) if order_depth.sell_orders else None

            # Calculate midprice using order book data.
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

            # Wait until we have a full window.
            if len(price_history) < sq_mem["rolling_window_size"]:
                result[product] = []
                continue

            # Compute moving average and standard deviation.
            avg_price = sum(price_history) / len(price_history)
            variance = sum((p - avg_price) ** 2 for p in price_history) / len(price_history)
            std_dev = math.sqrt(variance)
            k = 2.0  # fixed threshold multiplier
            upper_band = avg_price + k * std_dev
            lower_band = avg_price - k * std_dev

            # Compute momentum as difference from previous price.
            momentum = 0.0
            if len(price_history) >= 2:
                momentum = price_history[-1] - price_history[-2]

            current_position = state.position.get(product, 0)
            max_position = 50
            trade_size = 10

            # Adaptive decision making:
            # When price is above upper band:
            if midprice > upper_band:
                if momentum > 0:
                    # Trend following: price still rising so go long.
                    if current_position <= 0:
                        available_buy = max_position - current_position
                        if available_buy > 0:
                            qty = min(trade_size, available_buy)
                            price = best_ask if best_ask is not None else midprice
                            orders.append(Order(product, price, qty))
                            print(f"[ADAPTIVE] Trend Long: Buying {qty} at {price:.2f} (midprice={midprice:.2f}, avg={avg_price:.2f})")
                else:
                    # Mean reversion: price likely to fall => short.
                    if current_position >= 0:
                        available_sell = max_position - current_position
                        if available_sell > 0:
                            qty = min(trade_size, available_sell)
                            price = best_bid if best_bid is not None else midprice
                            orders.append(Order(product, price, -qty))
                            print(f"[ADAPTIVE] Mean Reversion Short: Shorting {qty} at {price:.2f} (midprice={midprice:.2f}, avg={avg_price:.2f})")
            # When price is below lower band:
            elif midprice < lower_band:
                if momentum < 0:
                    # Trend following: price falling => go short.
                    if current_position >= 0:
                        available_sell = max_position - current_position
                        if available_sell > 0:
                            qty = min(trade_size, available_sell)
                            price = best_bid if best_bid is not None else midprice
                            orders.append(Order(product, price, -qty))
                            print(f"[ADAPTIVE] Trend Short: Shorting {qty} at {price:.2f} (midprice={midprice:.2f}, avg={avg_price:.2f})")
                else:
                    # Mean reversion: price likely to rise => go long.
                    if current_position <= 0:
                        available_buy = max_position - current_position
                        if available_buy > 0:
                            qty = min(trade_size, available_buy)
                            price = best_ask if best_ask is not None else midprice
                            orders.append(Order(product, price, qty))
                            print(f"[ADAPTIVE] Mean Reversion Long: Buying {qty} at {price:.2f} (midprice={midprice:.2f}, avg={avg_price:.2f})")

            # Common exit rules:
            if current_position > 0 and midprice < avg_price:
                # For long positions, exit when price falls below the average.
                price = best_bid if best_bid is not None else midprice
                orders.append(Order(product, price, -current_position))
                print(f"[ADAPTIVE] Exiting Long of {current_position} at {price:.2f} (avg={avg_price:.2f})")
            if current_position < 0 and midprice > avg_price:
                # For short positions, cover when price rises above the average.
                price = best_ask if best_ask is not None else midprice
                orders.append(Order(product, price, -current_position))
                print(f"[ADAPTIVE] Covering Short of {current_position} at {price:.2f} (avg={avg_price:.2f})")

            # Risk management check.
            total_order_qty = sum(o.quantity for o in orders)
            if abs(current_position + total_order_qty) > max_position:
                print("[ADAPTIVE] Order size breaches limit. Cancelling orders.")
                orders = []

            result[product] = orders

        traderData = jsonpickle.encode(memory)
        conversions = 0
        return result, conversions, traderData
