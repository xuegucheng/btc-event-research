"""Streaming one-second features for sorted Binance aggregate trades."""
from itertools import groupby
from decimal import Decimal


def features(trades):
    previous = -1
    for second, group in groupby(trades, lambda x: int(x["ts_ms"]) // 1000):
        if second <= previous:
            raise ValueError("unordered seconds")
        previous = second
        total = signed = largest = Decimal(0)
        count = balance = 0
        for trade in group:
            qty = Decimal(str(trade["qty"]))
            maker = str(trade["buyer_maker"]).lower()
            if maker not in ("true", "false") or not qty.is_finite() or qty <= 0:
                raise ValueError(trade)
            direction = -1 if maker == "true" else 1
            total += qty
            signed += direction * qty
            balance += direction
            count += 1
            largest = max(largest, qty)
        yield dict(available_ts=second+1, volume=total, signed_volume=signed,
                   count=count, count_balance=balance, max_share=largest/total)


if __name__ == "__main__":
    import sys
    import csv
    writer = None
    for row in features(csv.DictReader(sys.stdin)):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
