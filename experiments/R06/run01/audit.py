"""Independent UTC-minute reconstruction of the main and additional test periods."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import zipfile
from decimal import Decimal

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2]/"data/r06"


def check(label, start, days, stamps):
    prices = {}
    for stamp in stamps:
        with zipfile.ZipFile(CACHE/f"index-{stamp}.zip") as z:
            for line in z.open(z.namelist()[0]):
                stamp_ms, price, *_ = line.split(b",")
                if stamp_ms.isdigit():
                    minute = int(stamp_ms)//60000
                    assert minute not in prices
                    prices[minute] = Decimal(price.decode())
    first = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())//60
    end = first + days*1440
    assert set(prices) == set(range(first, end))
    with (HERE/"events.csv").open(encoding="utf8") as f:
        saved = [r for r in csv.DictReader(f) if r["period"] == label]
    cursor = 0
    t = first + 5
    while t+15 < end:
        if prices[t] > prices[t-5]*(1-Decimal(".0023471560562991376")):
            t += 5
            continue
        row = saved[cursor]
        assert row["utc"] == datetime.fromtimestamp(t*60, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        if t-65 < first:
            assert not row["trend"]
        else:
            assert (float(row["trend"]) > 0) == (prices[t-5] > prices[t-65])
        for d in (1, 3, 5):
            diff = prices[t+d+10]-prices[t+d]
            assert float(row[f"w{d}"]) == (diff>0)-(diff<0)
        cursor += 1
        t += 15
    assert cursor == len(saved)
    print(label, cursor, "verified")


if __name__ == "__main__":
    check("holdout", "2026-07-01", 153, [f"2026-{m:02}" for m in range(7,12)])
    check("new24", "2026-12-01", 24, [f"2026-12-{d:02}" for d in range(1,25)])
