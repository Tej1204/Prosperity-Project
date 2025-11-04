from datamodel import OrderDepth, TradingState, Order
from typing import List, Tuple, Dict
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

        # Initialize persistent memory for basket arbitrage if not present.
        if "basket_arbitrage" not in memory:
            memory["basket_arbitrage"] = {}

        result = {}

        # Helper: Get mid price from the order depth.
        def get_mid_price(order_depth: OrderDepth):
            if order_depth.buy_orders and order_depth.sell_orders:
                best_bid = max(order_depth.buy_orders.keys())
                best_ask = min(order_depth.sell_orders.keys())
                return (best_bid + best_ask) / 2.0
            elif order_depth.buy_orders:
                return max(order_depth.buy_orders.keys())
            elif order_depth.sell_orders:
                return min(order_depth.sell_orders.keys())
            else:
                return None

        # Define products we need.
        products = ["CROISSANTS", "JAMS", "DJEMBES", "PICNIC_BASKET1", "PICNIC_BASKET2"]
        mid_prices = {}
        for product in products:
            if product in state.order_depths:
                order_depth = state.order_depths[product]
                mid = get_mid_price(order_depth)
                if mid is not None:
                    mid_prices[product] = mid

        # Compute fair values for both baskets based on underlying mid prices.
        # PICNIC_BASKET1: 6 CROISSANTS, 3 JAMS, 1 DJEMBE.
        if all(comp in mid_prices for comp in ["CROISSANTS", "JAMS", "DJEMBES"]):
            basket1_fair = 6 * mid_prices["CROISSANTS"] + 3 * mid_prices["JAMS"] + 1 * mid_prices["DJEMBES"]
        else:
            basket1_fair = None

        # PICNIC_BASKET2: 4 CROISSANTS, 2 JAMS.
        if all(comp in mid_prices for comp in ["CROISSANTS", "JAMS"]):
            basket2_fair = 4 * mid_prices["CROISSANTS"] + 2 * mid_prices["JAMS"]
        else:
            basket2_fair = None

        # Helper: A threshold function (tiny margin based on fair value).
        def threshold(fair_val):
            return fair_val * 0.00025  # previous setting

        # Risk-control: Only trade if effective spread is at least this absolute amount.
        min_abs_spread = 50  # Adjust this parameter as needed.

        # Trade size.
        basket_trade_size = 10

        # Dictionary to store orders.
        orders_to_send = {}

        # Process both baskets.
        for basket, fair_val in [("PICNIC_BASKET1", basket1_fair), ("PICNIC_BASKET2", basket2_fair)]:
            if fair_val is None or basket not in state.order_depths:
                continue

            basket_depth = state.order_depths[basket]
            basket_mid = get_mid_price(basket_depth)
            if basket_mid is None:
                continue

            # Compute the difference between computed fair value and basket market price.
            diff = fair_val - basket_mid
            # Our condition margin is the higher of the dynamic threshold and the minimum absolute spread.
            condition_margin = max(threshold(fair_val), min_abs_spread)

            # Debug info.
            print(f"[DEBUG] {basket}: Fair Value = {fair_val:.2f}, Basket Mid = {basket_mid:.2f}, Diff = {diff:.2f}, Condition Margin = {condition_margin:.2f}")

            orders = []
            # Define underlying components.
            if basket == "PICNIC_BASKET1":
                comp_dict = {"CROISSANTS": 6, "JAMS": 3, "DJEMBES": 1}
            elif basket == "PICNIC_BASKET2":
                comp_dict = {"CROISSANTS": 4, "JAMS": 2}

            # UNDERVALUE CASE: Fair value (computed) is higher than market price.
            if diff >= condition_margin:
                if basket_depth.sell_orders:
                    best_ask_basket = min(basket_depth.sell_orders.keys())
                    orders.append(Order(basket, best_ask_basket, basket_trade_size))
                for comp, multiplier in comp_dict.items():
                    if comp in state.order_depths:
                        comp_depth = state.order_depths[comp]
                        if comp_depth.buy_orders:
                            best_bid_comp = max(comp_depth.buy_orders.keys())
                            orders.append(Order(comp, best_bid_comp, -basket_trade_size * multiplier))
                print(f"[ARB BUY] {basket}: Executing trade because diff {diff:.2f} >= condition margin {condition_margin:.2f}.")
            
            # OVERVALUE CASE: Market price is higher than computed fair value.
            elif -diff >= condition_margin:
                if basket_depth.buy_orders:
                    best_bid_basket = max(basket_depth.buy_orders.keys())
                    orders.append(Order(basket, best_bid_basket, -basket_trade_size))
                for comp, multiplier in comp_dict.items():
                    if comp in state.order_depths:
                        comp_depth = state.order_depths[comp]
                        if comp_depth.sell_orders:
                            best_ask_comp = min(comp_depth.sell_orders.keys())
                            orders.append(Order(comp, best_ask_comp, basket_trade_size * multiplier))
                print(f"[ARB SELL] {basket}: Executing trade because -diff {-diff:.2f} >= condition margin {condition_margin:.2f}.")
            
            orders_to_send[basket] = orders

        # For all other products, maintain empty order lists.
        for product in state.order_depths:
            if product not in orders_to_send:
                orders_to_send.setdefault(product, [])

        # Build final result dictionary.
        for product, orders in orders_to_send.items():
            result[product] = orders

        traderData = jsonpickle.encode(memory)
        conversions = 0
        return result, conversions, traderData
