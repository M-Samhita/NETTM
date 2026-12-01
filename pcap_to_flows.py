"""pcap_to_flows.py - convert a Wireshark/tcpdump capture into bidirectional flows.
Usage:  python pcap_to_flows.py capture.pcapng out_flows.csv
"""
import sys
import pandas as pd
from scapy.utils import PcapReader
from nettm_flow import FlowTable, parse_packet, CSV_COLUMNS


def pcap_to_flows(pcap_path, idle_timeout=15.0, verbose=True):
    table, rows, n, last_ts = FlowTable(idle_timeout=idle_timeout), [], 0, 0.0
    with PcapReader(pcap_path) as reader:
        for pkt in reader:
            parsed = parse_packet(pkt)
            if parsed is None:
                continue
            ts = parsed[0]
            last_ts = ts
            table.add_packet(*parsed)
            n += 1
            if n % 2000 == 0:
                rows.extend(table.expire(ts))
            if verbose and n % 50000 == 0:
                print(f"  {n:,} IP packets processed...", flush=True)
    rows.extend(table.expire(last_ts, flush=True))
    df = pd.DataFrame(rows, columns=CSV_COLUMNS).sort_values("start_time").reset_index(drop=True)
    return df, n


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    df, n = pcap_to_flows(src)
    df.to_csv(dst, index=False)
    print(f"{n:,} IP packets -> {len(df):,} flows saved to {dst}")
