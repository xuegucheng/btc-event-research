"""Short public snapshot/stream check. No trading or background service."""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
import requests
from websockets.sync.client import connect

MARKETS = {
    "spot": ("wss://data-stream.binance.vision/ws/", "https://data-api.binance.vision/api/v3/depth"),
    "perp": ("wss://fstream.binance.com/public/ws/", "https://fapi.binance.com/fapi/v1/depth"),
}


def apply(side, changes):
    for p,q in changes:
        if Decimal(q):
            side[Decimal(p)] = Decimal(q)
        else:
            side.pop(Decimal(p),None)


def probe(kind):
    stream,url = MARKETS[kind]
    try:
        with connect(stream+"btcusdt@depth@100ms",open_timeout=10,close_timeout=2) as ws:
            first = json.loads(ws.recv(timeout=8))
            r = requests.get(url,params={"symbol":"BTCUSDT","limit":1000},timeout=10)
            r.raise_for_status()
            snap = r.json()
            last = snap["lastUpdateId"]
            bids,asks = {},{}
            apply(bids,snap["bids"])
            apply(asks,snap["asks"])
            n = 0
            for k in range(500):
                e = first if not k else json.loads(ws.recv(timeout=5))
                target = last + int(kind=="spot")
                if e["u"] < target:
                    continue
                if (kind=="perp" and n):
                    assert e["pu"] == last, "broken pu"
                else:
                    assert e["U"] <= target <= e["u"], "snapshot gap"
                apply(bids,e["b"])
                apply(asks,e["a"])
                assert max(bids)<min(asks), "crossed book"
                last = e["u"]
                n += 1
                if n==100:
                    return dict(market=kind, snapshot=snap["lastUpdateId"], last=last,
                                updates=n, first_ms=first["E"], last_ms=e["E"])
            raise ValueError("snapshot too far ahead")
    except Exception as exc:
        return dict(market=kind,error=type(exc).__name__, detail=str(exc)[:180])


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        print(json.dumps(list(pool.map(probe,MARKETS)),indent=2))
