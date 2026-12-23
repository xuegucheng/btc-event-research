import argparse
import csv
from decimal import Decimal
from pathlib import Path


def evaluate(rows, delay=1, horizon=600, payout=Decimal("0.8")):
    if delay < 1 or horizon < 1 or not payout.is_finite() or payout <= 0:
        raise ValueError("invalid settings")
    prices = {}
    events = []
    last = -1
    for row in rows:
        t, p, side = int(row["ts"]), Decimal(row["index"]), int(row["signal"])
        if t <= last or not p.is_finite() or p <= 0 or side not in (-1, 0, 1):
            raise ValueError(row)
        last = t
        prices[t] = p
        if side:
            events.append((t, side))
    win = loss = tie = missing = overlap = 0
    free = -1
    for t, side in events:
        if t < free:
            overlap += 1
            continue
        start = t + delay
        free = start + horizon
        if start not in prices or free not in prices:
            missing += 1
            continue
        move = side * (prices[free] - prices[start])
        win += move > 0
        loss += move < 0
        tie += move == 0
    n = win + loss + tie
    return dict(win=win, loss=loss, tie=tie, missing=missing, overlap=overlap,
                win_rate=win/(win+loss) if win+loss else None,
                mean_net=(win*payout-loss)/n if n else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("file", type=Path)
    cli.add_argument("--delay", type=int, default=1)
    cli.add_argument("--horizon", type=int, default=600)
    cli.add_argument("--payout", type=Decimal, default=Decimal("0.8"))
    args = cli.parse_args()
    with args.file.open(encoding="utf-8-sig") as f:
        print(evaluate(csv.DictReader(f), args.delay, args.horizon, args.payout))
