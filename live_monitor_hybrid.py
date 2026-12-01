"""
live_monitor_hybrid.py - NETTM live network anomaly monitor (hybrid AE-GMM + XGBoost + site-calibrated rule)

  python live_monitor_hybrid.py                      # live capture (Windows: run VS Code/terminal as Administrator, Npcap installed)
  python live_monitor_hybrid.py --iface "Wi-Fi"      # pick an interface
  python live_monitor_hybrid.py --pcap capture.pcap  # replay a capture through the exact same pipeline (no admin needed)
  python live_monitor_hybrid.py --xgb-threshold 0.9  # more sensitive (more false alarms)

Alert rule (see README):  p_xgb >= xgb_threshold  OR  reconstruction_error >= site threshold.
Every alerted flow is appended to live_alerts_v2.csv.  Console/desktop alerts are rate-limited per (src, dst).
"""
import argparse, csv, os, sys, threading, time
import joblib
import pandas as pd

from nettm_flow import FlowTable, parse_packet, NUMERIC_FEATURES, CATEGORICAL_FEATURES

try:
    import winsound
except ImportError:
    winsound = None
try:
    from plyer import notification
except Exception:
    notification = None

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
ALERT_FIELDS = ["time", "srcip", "dstip", "proto", "sport", "dsport", "service", "state", "spkts", "dpkts",
                "sbytes", "dbytes", "recon_err", "p_xgb", "p_lr", "reason", "severity"]


class Engine:
    def __init__(self, model, alerts_path, notify=True, cooldown=30.0):
        self.model, self.alerts_path, self.notify, self.cooldown = model, alerts_path, notify, cooldown
        self.last_shown, self.suppressed = {}, {}
        self.n_flows = self.n_alerts = 0
        self.last_notify = 0.0
        new = not os.path.exists(alerts_path)
        self.fh = open(alerts_path, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.fh, fieldnames=ALERT_FIELDS)
        if new:
            self.writer.writeheader()

    def handle_flows(self, flows):
        if not flows:
            return
        df = pd.DataFrame(flows)
        scores = self.model.scores(df[COLS])
        flags = self.model.decide(scores)
        self.n_flows += len(df)
        for i in flags.index[flags["alert"]]:
            f, s, fl = df.loc[i], scores.loc[i], flags.loc[i]
            reason = "+".join(n for n, hit in (("xgb", fl["xgb"]), ("recon", fl["recon"])) if hit)
            severity = "HIGH" if (fl["xgb"] and fl["recon"]) else "MEDIUM"
            rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f["start_time"])),
                   "srcip": f["srcip"], "dstip": f["dstip"], "proto": f["proto"], "sport": f["sport"],
                   "dsport": f["dsport"], "service": f["service"], "state": f["state"], "spkts": f["spkts"],
                   "dpkts": f["dpkts"], "sbytes": f["sbytes"], "dbytes": f["dbytes"],
                   "recon_err": round(float(s["recon_err"]), 5), "p_xgb": round(float(s["p_xgb"]), 4),
                   "p_lr": round(float(s["p_lr"]), 4), "reason": reason, "severity": severity}
            self.writer.writerow(rec)
            self.n_alerts += 1
            self._announce(rec, float(f["start_time"]))
        self.fh.flush()

    @staticmethod
    def _addr(ip, port):
        return f"[{ip}]:{port}" if ":" in str(ip) else f"{ip}:{port}"

    def _announce(self, rec, ts):
        """Rate limit: skip if this (src,dst) pair OR this (dst,port) target was already announced recently.
        Keeps a spoofed-source flood from printing thousands of lines. Every alert is still logged to CSV."""
        k_pair = (rec["srcip"], rec["dstip"])
        k_tgt = ("target", rec["dstip"], rec["dsport"])
        pair_recent = ts - self.last_shown.get(k_pair, -1e18) < self.cooldown
        tgt_recent = ts - self.last_shown.get(k_tgt, -1e18) < self.cooldown
        if pair_recent or tgt_recent:
            k = k_pair if pair_recent else k_tgt
            self.suppressed[k] = self.suppressed.get(k, 0) + 1
            return
        extra = self.suppressed.pop(k_pair, 0) + self.suppressed.pop(k_tgt, 0)
        self.last_shown[k_pair] = self.last_shown[k_tgt] = ts
        tail = f"  (+{extra} similar alerts suppressed)" if extra else ""
        print(f"[{rec['severity']}] {rec['time']}  {self._addr(rec['srcip'], rec['sport'])} -> "
              f"{self._addr(rec['dstip'], rec['dsport'])} {rec['proto']}/{rec['service']}  "
              f"recon={rec['recon_err']}  xgb={rec['p_xgb']}  ({rec['reason']}){tail}", flush=True)
        if self.notify and time.time() - self.last_notify > 10:
            self.last_notify = time.time()
            if winsound:
                try:
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                except Exception:
                    pass
            if notification:
                try:
                    notification.notify(title="NETTM anomaly detected",
                                        message=f"{rec['srcip']} -> {rec['dstip']}:{rec['dsport']} ({rec['reason']})", timeout=6)
                except Exception:
                    pass

    def summary(self):
        left = sum(self.suppressed.values())
        print(f"\nSummary: {self.n_flows:,} flows scored, {self.n_alerts:,} alerts logged to {self.alerts_path}"
              + (f" ({left} not printed because of rate limiting)" if left else ""))


def load_model(path):
    try:
        return joblib.load(path)
    except Exception as e:
        sys.exit(f"Could not load {path}: {e}\nThe model file depends on your scikit-learn/xgboost versions. "
                 f"Rebuild it on this PC with:\n  python train_hybrid.py --unsw-dir <folder with UNSW-NB15_1..3.csv>\n"
                 f"  python calibrate_site.py --benign data/baseline_flows.csv:0.7 --benign data/test_flows.csv")


def run_replay(engine, pcap, idle):
    from scapy.utils import PcapReader
    table, n, last = FlowTable(idle_timeout=idle), 0, 0.0
    with PcapReader(pcap) as reader:
        for pkt in reader:
            p = parse_packet(pkt)
            if p is None:
                continue
            last = p[0]
            table.add_packet(*p)
            n += 1
            if n % 2000 == 0:
                engine.handle_flows(table.expire(last))
    engine.handle_flows(table.expire(last, flush=True))
    print(f"Replayed {n:,} IP packets from {pcap}")


def run_live(engine, iface, idle):
    from scapy.all import AsyncSniffer
    table, lock = FlowTable(idle_timeout=idle), threading.Lock()

    def on_packet(pkt):
        p = parse_packet(pkt)
        if p is not None:
            with lock:
                table.add_packet(*p)

    sniffer = AsyncSniffer(prn=on_packet, store=False, iface=iface)
    sniffer.start()
    print(f"Monitoring {'default interface' if not iface else iface} - flows are scored after they end "
          f"(up to {idle:.0f}s idle). Press Ctrl+C to stop.\n", flush=True)
    last_status = time.time()
    try:
        while True:
            time.sleep(1.0)
            with lock:
                done = table.expire(time.time())
            engine.handle_flows(done)
            if time.time() - last_status > 60:
                last_status = time.time()
                print(f"  ... {engine.n_flows:,} flows scored, {engine.n_alerts} alerts so far", flush=True)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        try:
            sniffer.stop()
        except Exception:
            pass
        with lock:
            engine.handle_flows(table.expire(time.time(), flush=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "models", "hybrid_ids.pkl"))
    ap.add_argument("--alerts", default=os.path.join(HERE, "live_alerts_v2.csv"))
    ap.add_argument("--pcap", help="replay this capture instead of sniffing live")
    ap.add_argument("--iface", default=None)
    ap.add_argument("--idle-timeout", type=float, default=15.0)
    ap.add_argument("--xgb-threshold", type=float, default=None, help="override XGBoost threshold (default from calibration)")
    ap.add_argument("--no-notify", action="store_true")
    a = ap.parse_args()
    model = load_model(a.model)
    if a.xgb_threshold is not None:
        model.thresholds["xgb"] = a.xgb_threshold
    t = model.thresholds
    print(f"Model loaded.  Alert rule: p_xgb >= {t['xgb']}  OR  recon_err >= {t['recon']:.5f}\n")
    engine = Engine(model, a.alerts, notify=not a.no_notify)
    try:
        run_replay(engine, a.pcap, a.idle_timeout) if a.pcap else run_live(engine, a.iface, a.idle_timeout)
    finally:
        engine.summary()
        engine.fh.close()


if __name__ == "__main__":
    main()
