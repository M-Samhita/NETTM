"""
collect_baseline.py - record flows from YOUR normal usage so the detector can be calibrated to your network.

  python collect_baseline.py --minutes 60 --out data/my_baseline_flows.csv

Browse, stream, work as you normally would while it runs (admin rights + Npcap needed on Windows).
Then:   python calibrate_site.py --benign data/my_baseline_flows.csv
More data = better threshold.  Aim for several hours spread over different days.
Only record traffic you believe is benign - attacks mixed in would teach the detector to ignore them.
"""
import argparse, os, threading, time
import pandas as pd
from nettm_flow import FlowTable, parse_packet, CSV_COLUMNS

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=30)
ap.add_argument("--out", default="data/my_baseline_flows.csv")
ap.add_argument("--iface", default=None)
a = ap.parse_args()

from scapy.all import AsyncSniffer
table, lock, rows = FlowTable(), threading.Lock(), []


def on_packet(pkt):
    p = parse_packet(pkt)
    if p is not None:
        with lock:
            table.add_packet(*p)


os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
sniffer = AsyncSniffer(prn=on_packet, store=False, iface=a.iface)
sniffer.start()
end = time.time() + a.minutes * 60
print(f"Collecting baseline for {a.minutes:g} min -> {a.out}  (Ctrl+C to stop early)", flush=True)
try:
    while time.time() < end:
        time.sleep(1)
        with lock:
            rows.extend(table.expire(time.time()))
        if int(time.time()) % 30 == 0:
            print(f"  {len(rows):,} flows so far", flush=True)
except KeyboardInterrupt:
    pass
finally:
    sniffer.stop()
    with lock:
        rows.extend(table.expire(time.time(), flush=True))
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(a.out, index=False)
    print(f"Saved {len(rows):,} flows to {a.out}")
