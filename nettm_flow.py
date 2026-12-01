"""
nettm_flow.py - bidirectional flow builder shared by EVERY NETTM script.

Why this file exists
--------------------
The old extract_flows.py / live_monitor.py built one-way flows with dbytes=0,
dpkts=0, state='CON' and service='unknown' hard-coded.  The model was trained on
UNSW-NB15 (real two-way flows), so every live flow looked abnormal.

This module builds real two-way flows and computes the UNSW-NB15 (Argus-style)
features that can be measured honestly from a packet capture.  The SAME code is
used for offline pcap files, baseline collection and live monitoring, so there
is no training/serving skew inside your own pipeline.

Units follow UNSW-NB15:
  dur (s) | sbytes/dbytes (IP bytes) | sload/dload (bits/s, Argus formula)
  sintpkt/dintpkt (ms) | sjit/djit (ms, std-dev of inter-arrival) | tcprtt etc. (s)
"""
import math

from scapy.layers.inet import IP, TCP, UDP, ICMP
from scapy.layers.inet6 import IPv6

NUMERIC_FEATURES = [
    "dur", "sbytes", "dbytes", "spkts", "dpkts", "sload", "dload",
    "smeansz", "dmeansz", "sintpkt", "dintpkt", "sjit", "djit",
    "tcprtt", "synack", "ackdat",
    # UNSW-NB15 "connection context" counters, computed over the last 100 finished flows
    "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
]
CT_FEATURES = NUMERIC_FEATURES[-7:]
CATEGORICAL_FEATURES = ["proto", "state", "service"]
ID_FIELDS = ["start_time", "srcip", "dstip", "sport", "dsport"]
CSV_COLUMNS = ID_FIELDS + CATEGORICAL_FEATURES + NUMERIC_FEATURES

PROTO_CATS = ["tcp", "udp", "icmp", "other"]
STATE_CATS = ["FIN", "CON", "INT", "REQ", "RST", "other"]
SERVICE_CATS = ["-", "dns", "http", "ftp", "ftp-data", "smtp", "ssh", "pop3", "other"]

_PORT_SERVICE = {
    53: "dns", 80: "http", 8080: "http", 21: "ftp", 20: "ftp-data",
    22: "ssh", 25: "smtp", 587: "smtp", 465: "smtp", 110: "pop3",
}

FIN, SYN, RST, ACK = 0x01, 0x02, 0x04, 0x10


def service_from_ports(proto, sport, dport):
    if proto not in ("tcp", "udp"):
        return "-"
    return _PORT_SERVICE.get(dport) or _PORT_SERVICE.get(sport) or "-"


def parse_packet(pkt):
    """scapy packet -> (ts, src, dst, proto, sport, dport, ip_len, tcp_flags) or None.
    Handles IPv4 AND IPv6 (most modern home traffic is IPv6 / QUIC)."""
    if IP in pkt:
        l3 = pkt[IP]
        length, icmp_like = int(l3.len), ICMP in pkt
    elif IPv6 in pkt:
        l3 = pkt[IPv6]
        length, icmp_like = int(l3.plen) + 40, int(l3.nh) == 58
    else:
        return None
    flags, sport, dport = 0, 0, 0
    if TCP in pkt:
        proto, sport, dport, flags = "tcp", int(pkt[TCP].sport), int(pkt[TCP].dport), int(pkt[TCP].flags)
    elif UDP in pkt:
        proto, sport, dport = "udp", int(pkt[UDP].sport), int(pkt[UDP].dport)
    elif icmp_like:
        proto = "icmp"
    else:
        proto = "other"
    return float(pkt.time), l3.src, l3.dst, proto, sport, dport, length, flags


class _Welford:
    __slots__ = ("n", "mean", "m2")

    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def add(self, x):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def std(self):
        return math.sqrt(self.m2 / self.n) if self.n > 1 else 0.0


class _Flow:
    __slots__ = ("src", "dst", "sport", "dport", "proto", "t0", "t_last",
                 "sbytes", "dbytes", "spkts", "dpkts", "s_last", "d_last",
                 "s_it", "d_it", "syn_t", "synack_t", "ack_t",
                 "s_fin", "d_fin", "rst", "closed_at")

    def __init__(self, ts, src, dst, sport, dport, proto):
        self.src, self.dst, self.sport, self.dport, self.proto = src, dst, sport, dport, proto
        self.t0 = self.t_last = ts
        self.sbytes = self.dbytes = self.spkts = self.dpkts = 0
        self.s_last = self.d_last = None
        self.s_it, self.d_it = _Welford(), _Welford()
        self.syn_t = self.synack_t = self.ack_t = None
        self.s_fin = self.d_fin = self.rst = False
        self.closed_at = None

    def add(self, ts, forward, length, flags):
        self.t_last = ts
        if forward:
            self.sbytes += length
            self.spkts += 1
            if self.s_last is not None:
                self.s_it.add(max(ts - self.s_last, 0.0) * 1000.0)
            self.s_last = ts
        else:
            self.dbytes += length
            self.dpkts += 1
            if self.d_last is not None:
                self.d_it.add(max(ts - self.d_last, 0.0) * 1000.0)
            self.d_last = ts
        if self.proto == "tcp":
            if forward and (flags & SYN) and not (flags & ACK) and self.syn_t is None:
                self.syn_t = ts
            elif (not forward) and (flags & SYN) and (flags & ACK) and self.synack_t is None:
                self.synack_t = ts
            elif forward and (flags & ACK) and not (flags & SYN) and self.synack_t is not None and self.ack_t is None:
                self.ack_t = ts
            if flags & FIN:
                if forward:
                    self.s_fin = True
                else:
                    self.d_fin = True
            if flags & RST:
                self.rst = True
            if self.closed_at is None and (self.rst or (self.s_fin and self.d_fin)):
                self.closed_at = ts

    def state(self):
        if self.proto == "tcp":
            if self.rst:
                return "RST"
            if self.s_fin or self.d_fin:
                return "FIN"
            return "CON" if self.dpkts > 0 else "INT"
        if self.proto == "udp":
            return "CON" if self.dpkts > 0 else "INT"
        return "INT"

    def features(self):
        dur = max(self.t_last - self.t0, 0.0)
        smean = self.sbytes / self.spkts if self.spkts else 0.0
        dmean = self.dbytes / self.dpkts if self.dpkts else 0.0
        # Argus formula (verified against UNSW-NB15): load = 8*(bytes - mean packet size)/dur
        sload = 8.0 * max(self.sbytes - smean, 0.0) / dur if dur > 0 else 0.0
        dload = 8.0 * max(self.dbytes - dmean, 0.0) / dur if dur > 0 else 0.0
        synack = (self.synack_t - self.syn_t) if (self.syn_t is not None and self.synack_t is not None) else 0.0
        ackdat = (self.ack_t - self.synack_t) if (self.ack_t is not None and self.synack_t is not None) else 0.0
        return {
            "start_time": round(self.t0, 6),
            "srcip": self.src, "dstip": self.dst,
            "sport": self.sport, "dsport": self.dport,
            "proto": self.proto,
            "state": self.state(),
            "service": service_from_ports(self.proto, self.sport, self.dport),
            "dur": dur,
            "sbytes": self.sbytes, "dbytes": self.dbytes,
            "spkts": self.spkts, "dpkts": self.dpkts,
            "sload": sload, "dload": dload,
            "smeansz": smean, "dmeansz": dmean,
            "sintpkt": self.s_it.mean, "dintpkt": self.d_it.mean,
            "sjit": self.s_it.std(), "djit": self.d_it.std(),
            "tcprtt": synack + ackdat, "synack": synack, "ackdat": ackdat,
        }


class ConnectionContext:
    """UNSW-NB15 ct_* features: among the last 100 connections (including the current one) count those
    sharing service+source, service+destination, destination, source, source+dport, destination+sport,
    or source+destination.  These expose scans and floods, which are invisible inside a single flow."""

    def __init__(self, window=100):
        from collections import deque
        self.hist = deque(maxlen=window)

    def update(self, f):
        self.hist.append((f["srcip"], f["dstip"], f["sport"], f["dsport"], f["service"]))
        s, d, sp, dp, sv = self.hist[-1]
        c = dict.fromkeys(CT_FEATURES, 0)
        for (hs, hd, hsp, hdp, hsv) in self.hist:
            c["ct_srv_src"] += (hsv == sv and hs == s)
            c["ct_srv_dst"] += (hsv == sv and hd == d)
            c["ct_dst_ltm"] += (hd == d)
            c["ct_src_ltm"] += (hs == s)
            c["ct_src_dport_ltm"] += (hs == s and hdp == dp)
            c["ct_dst_sport_ltm"] += (hd == d and hsp == sp)
            c["ct_dst_src_ltm"] += (hs == s and hd == d)
        return c


class FlowTable:
    """Collects packets into bidirectional flows and emits finished flows."""

    def __init__(self, idle_timeout=15.0, active_timeout=120.0, close_linger=2.0):
        self.idle_timeout = idle_timeout
        self.active_timeout = active_timeout
        self.close_linger = close_linger
        self.flows = {}
        self.ctx = ConnectionContext(100)

    def add_packet(self, ts, src, dst, proto, sport, dport, length, flags=0):
        fwd = (proto, src, sport, dst, dport)
        rev = (proto, dst, dport, src, sport)
        flow = self.flows.get(fwd)
        forward = True
        if flow is None:
            flow = self.flows.get(rev)
            forward = False
        if flow is None:
            flow = _Flow(ts, src, dst, sport, dport, proto)
            self.flows[fwd] = flow
            forward = True
        flow.add(ts, forward, length, flags)

    def expire(self, now, flush=False):
        finished = []
        for key in list(self.flows):
            f = self.flows[key]
            if (flush
                    or (now - f.t_last) >= self.idle_timeout
                    or (now - f.t0) >= self.active_timeout
                    or (f.closed_at is not None and (now - f.closed_at) >= self.close_linger)):
                finished.append(f)
                del self.flows[key]
        finished.sort(key=lambda fl: fl.t_last)          # UNSW orders connections by last time
        out = []
        for fl in finished:
            feats = fl.features()
            feats.update(self.ctx.update(feats))
            out.append(feats)
        return out
