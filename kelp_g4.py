from datamodel import OrderDepth, TradingState, Order
from typing import List
import jsonpickle

class Trader:
    def run(self, state: TradingState):
        """
        Executes a refined trading strategy for 'KELP' using moving averages, dynamic sizing,
        and enhanced exit conditions to maximize profitability.
        
        Args:
            state (TradingState): Current trading state with order depths, positions, and timestamp.
        
        Returns:
            tuple: (result, conversions, traderData)
                   - result: Dict of product to list of orders.
                   - conversions: Number of conversions (0 here).
                   - traderData: Encoded memory for persistence.
        """
        # Initialize memory
        try:
            memory = jsonpickle.decode(state.traderData)
            if not isinstance(memory, dict):
                memory = {}
        except Exception:
            memory = {}
        
        for key in ["price_history", "avg_entry_price", "position_type", "entry_timestamp", "highest_profit"]:
            if key not in memory:
                memory[key] = [] if key == "price_history" else None if key != "highest_profit" else 0

        # Setup
        product = "KELP"
        orders: List[Order] = []
        if product not in state.order_depths:
            return {product: orders}, 0, jsonpickle.encode(memory)
        
        order_depth: OrderDepth = state.order_depths[product]

        # Price calculation
        best_bid = max(order_depth.buy_orders.keys()) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders.keys()) if order_depth.sell_orders else None
        midprice = (best_bid + best_ask) / 2.0 if best_bid and best_ask else best_bid or best_ask or (memory["price_history"][-1] if memory["price_history"] else 2000)
        
        memory["price_history"].append(midprice)
        if len(memory["price_history"]) > 50:
            memory["price_history"] = memory["price_history"][-50:]

        # Moving averages
        long_ma = sum(memory["price_history"][-10:]) / 10 if len(memory["price_history"]) >= 10 else midprice
        short_ma = sum(memory["price_history"][-3:]) / 3 if len(memory["price_history"]) >= 3 else midprice
        prev_short_ma = sum(memory["price_history"][-4:-1]) / 3 if len(memory["price_history"]) >= 4 else short_ma

        # Trading parameters
        entry_pct_threshold = 0.0003  # 0.03%
        profit_pct_threshold = 0.003  # 0.3%
        stop_loss_pct = 0.008  # 0.8%
        trailing_stop_pct = 0.002  # 0.2%
        max_position = 50
        base_trade_size = 5

        previous_price = memory["price_history"][-2] if len(memory["price_history"]) >= 2 else midprice
        current_position = state.position.get(product, 0)

        # Trend and signal strength
        short_ma_trend = "rising" if short_ma > prev_short_ma else "falling" if short_ma < prev_short_ma else "flat"
        price_change_pct = (midprice - previous_price) / previous_price if previous_price != 0 else 0
        signal_strength = abs(price_change_pct) / entry_pct_threshold
        trade_size = min(15, max(base_trade_size, int(base_trade_size * signal_strength)))  # Dynamic sizing

        # Entry logic
        if current_position >= 0 and midprice > long_ma and short_ma_trend == "falling" and price_change_pct >= entry_pct_threshold:
            available_sell = max_position - current_position
            order_quantity = min(trade_size, available_sell)
            if order_quantity > 0:
                trade_price = best_bid if best_bid else midprice
                orders.append(Order(product, trade_price, -order_quantity))
                memory["avg_entry_price"] = midprice
                memory["position_type"] = "short"
                memory["entry_timestamp"] = state.timestamp
                memory["highest_profit"] = midprice  # Track highest price for trailing stop
                print(f"Short entry: {order_quantity} at {trade_price}, signal strength {signal_strength:.2f}")

        elif current_position <= 0 and midprice < long_ma and short_ma_trend == "rising" and price_change_pct <= -entry_pct_threshold:
            available_buy = max_position + current_position
            order_quantity = min(trade_size, available_buy)
            if order_quantity > 0:
                trade_price = best_ask if best_ask else midprice
                orders.append(Order(product, trade_price, order_quantity))
                memory["avg_entry_price"] = midprice
                memory["position_type"] = "long"
                memory["entry_timestamp"] = state.timestamp
                memory["highest_profit"] = midprice  # Track lowest price for trailing stop
                print(f"Long entry: {order_quantity} at {trade_price}, signal strength {signal_strength:.2f}")

        # Exit logic
        if current_position != 0 and memory["avg_entry_price"]:
            time_elapsed = state.timestamp - memory["entry_timestamp"] if memory["entry_timestamp"] else 0
            
            if time_elapsed >= 5000:  # Time-based exit
                if memory["position_type"] == "short":
                    qty = -current_position
                    trade_price = best_ask if best_ask else midprice
                    orders.append(Order(product, trade_price, qty))
                    print(f"Time exit (short): Covering {qty} at {trade_price}")
                else:
                    qty = current_position
                    trade_price = best_bid if best_bid else midprice
                    orders.append(Order(product, trade_price, -qty))
                    print(f"Time exit (long): Selling {qty} at {trade_price}")
                memory.update({"avg_entry_price": None, "position_type": None, "entry_timestamp": None, "highest_profit": 0})

            elif memory["position_type"] == "short":
                profit_pct = (memory["avg_entry_price"] - midprice) / memory["avg_entry_price"]
                loss_pct = (midprice - memory["avg_entry_price"]) / memory["avg_entry_price"]
                memory["highest_profit"] = max(memory["highest_profit"], midprice)
                trailing_loss = (memory["highest_profit"] - midprice) / memory["highest_profit"]

                if profit_pct >= profit_pct_threshold or trailing_loss >= trailing_stop_pct:
                    qty = min(trade_size, -current_position)
                    trade_price = best_ask if best_ask else midprice
                    orders.append(Order(product, trade_price, qty))
                    print(f"Short exit: {qty} at {trade_price}, profit {profit_pct*100:.2f}% or trailing {trailing_loss*100:.2f}%")
                    if qty == -current_position:
                        memory.update({"avg_entry_price": None, "position_type": None, "entry_timestamp": None, "highest_profit": 0})
                elif loss_pct >= stop_loss_pct:
                    qty = -current_position
                    trade_price = best_ask if best_ask else midprice
                    orders.append(Order(product, trade_price, qty))
                    print(f"Stop-loss (short): {qty} at {trade_price}, loss {loss_pct*100:.2f}%")
                    memory.update({"avg_entry_price": None, "position_type": None, "entry_timestamp": None, "highest_profit": 0})

            elif memory["position_type"] == "long":
                profit_pct = (midprice - memory["avg_entry_price"]) / memory["avg_entry_price"]
                loss_pct = (memory["avg_entry_price"] - midprice) / memory["avg_entry_price"]
                memory["highest_profit"] = min(memory["highest_profit"], midprice)
                trailing_loss = (midprice - memory["highest_profit"]) / memory["highest_profit"]

                if profit_pct >= profit_pct_threshold or trailing_loss >= trailing_stop_pct:
                    qty = min(trade_size, current_position)
                    trade_price = best_bid if best_bid else midprice
                    orders.append(Order(product, trade_price, -qty))
                    print(f"Long exit: {qty} at {trade_price}, profit {profit_pct*100:.2f}% or trailing {trailing_loss*100:.2f}%")
                    if qty == current_position:
                        memory.update({"avg_entry_price": None, "position_type": None, "entry_timestamp": None, "highest_profit": 0})
                elif loss_pct >= stop_loss_pct:
                    qty = current_position
                    trade_price = best_bid if best_bid else midprice
                    orders.append(Order(product, trade_price, -qty))
                    print(f"Stop-loss (long): {qty} at {trade_price}, loss {loss_pct*100:.2f}%")
                    memory.update({"avg_entry_price": None, "position_type": None, "entry_timestamp": None, "highest_profit": 0})

        # Position limit check
        total_qty = sum(o.quantity for o in orders)
        if abs(current_position + total_qty) > max_position:
            print("Order exceeds position limit. Cancelling.")
            orders = []

        # Finalize
        print(f"Midprice: {midprice:.2f}, Long MA: {long_ma:.2f}, Short MA: {short_ma:.2f}, Position: {current_position}")
        return {product: orders}, 0, jsonpickle.encode(memory)