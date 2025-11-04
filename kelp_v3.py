from datamodel import OrderDepth, TradingState, Order
import jsonpickle

class Trader:
    def __init__(self):
        # Mean-reversion parameters
        self.adverse_volume = 15       # minimum depth to consider for mid calculation
        self.reversion_beta = -0.229   # strength of mean reversion
        self.take_width = 0.5          # required edge in ticks to trade
        self.limit = 50                # position limit for KELP

    def run(self, state: TradingState):
        # Initialize result dictionary with empty list for KELP
        result = { "KELP": [] }

        # Decode persistent memory
        try:
            memory = jsonpickle.decode(state.traderData)
            if not isinstance(memory, dict):
                memory = {}
        except Exception:
            memory = {}

        depth: OrderDepth = state.order_depths.get("KELP")
        if depth and depth.buy_orders and depth.sell_orders:
            best_ask = min(depth.sell_orders.keys())
            best_bid = max(depth.buy_orders.keys())

            # Compute robust midprice by filtering out thin levels
            filtered_ask = [p for p, q in depth.sell_orders.items() if abs(q) >= self.adverse_volume]
            filtered_bid = [p for p, q in depth.buy_orders.items() if q >= self.adverse_volume]
            mm_ask = min(filtered_ask) if filtered_ask else None
            mm_bid = max(filtered_bid) if filtered_bid else None

            if mm_ask is None or mm_bid is None:
                mmmid = (best_ask + best_bid) / 2.0
            else:
                mmmid = (mm_ask + mm_bid) / 2.0

            # Mean-reversion fair value
            last_mid = memory.get("kelp_last_price")
            if last_mid is not None:
                ret = (mmmid - last_mid) / last_mid
                fair = mmmid + mmmid * ret * self.reversion_beta
            else:
                fair = mmmid
            memory["kelp_last_price"] = mmmid

            # Current position
            pos = state.position.get("KELP", 0)

            # Take if the top-of-book offers edge
            # BUY signal
            if best_ask <= fair - self.take_width:
                ask_vol = -depth.sell_orders[best_ask]
                qty = min(ask_vol, self.limit - pos)
                if qty > 0:
                    result["KELP"].append(Order("KELP", best_ask, qty))

            # SELL signal
            if best_bid >= fair + self.take_width:
                bid_vol = depth.buy_orders[best_bid]
                qty = min(bid_vol, self.limit + pos)
                if qty > 0:
                    result["KELP"].append(Order("KELP", best_bid, -qty))

        # Encode and return
        traderData = jsonpickle.encode(memory)
        return result, 0, traderData