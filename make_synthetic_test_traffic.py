"""
make_synthetic_test_traffic.py - writes data/synthetic_attacks.pcap (a FILE only; nothing is sent on any network).

Crafts the packet patterns of four classic attacks so you can check that the detector reacts:
  1. TCP SYN port scan   (one host probing many ports, victim answers RST)
  2. SYN flood           (many half-open connection attempts to one port)
  3. UDP flood           (one very high-rate, large-packet flow)
  4. SSH brute force     (many short, repeated connections to port 22)
These are SYNTHETIC. They show the pipeline reacts to attack-like flow shapes; they are not a
substitute for testing with real attack tools on a lab network you own.
"""
import random
from scapy.layers.l2 import Ether
from scapy.layers.inet import IP, TCP, UDP
from scapy.utils import wrpcap

random.seed(7)
ATT, VIC = "192.168.29.50", "192.168.29.167"
pkts, t = [], 1_700_000_000.0


def add(p, ts):
    p = Ether() / p
    p.time = ts
    pkts.append(p)


labels = {}
# 1. SYN port scan: 400 ports, 2 ms apart, victim answers RST/ACK
start = len(pkts)
for i, port in enumerate(random.sample(range(1, 10000), 400)):
    sp = 40000 + i
    add(IP(src=ATT, dst=VIC, ttl=64) / TCP(sport=sp, dport=port, flags="S", window=1024), t)
    add(IP(src=VIC, dst=ATT, ttl=128) / TCP(sport=port, dport=sp, flags="RA", window=0), t + 0.0004)
    t += 0.002
labels["port_scan"] = "400 flows"
t += 30
# 2. SYN flood: 1500 SYNs from spoofed sources to port 80, no replies
for i in range(1500):
    add(IP(src=f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}", dst=VIC, ttl=random.randint(30, 64))
        / TCP(sport=random.randint(1024, 65535), dport=80, flags="S", window=8192), t)
    t += 0.0005
t += 30
# 3. UDP flood: one flow, 6000 packets x 1400 B in ~3 s
for i in range(6000):
    add(IP(src=ATT, dst=VIC, ttl=64) / UDP(sport=5353, dport=9999) / ("X" * 1372), t)
    t += 0.0005
t += 30
# 4. SSH brute force: 150 short connections with full handshake, a few packets, FIN
for i in range(150):
    sp = 50000 + i
    add(IP(src=ATT, dst=VIC) / TCP(sport=sp, dport=22, flags="S"), t)
    add(IP(src=VIC, dst=ATT) / TCP(sport=22, dport=sp, flags="SA"), t + 0.001)
    add(IP(src=ATT, dst=VIC) / TCP(sport=sp, dport=22, flags="A"), t + 0.002)
    add(IP(src=ATT, dst=VIC) / TCP(sport=sp, dport=22, flags="PA") / ("A" * 40), t + 0.01)
    add(IP(src=VIC, dst=ATT) / TCP(sport=22, dport=sp, flags="PA") / ("B" * 60), t + 0.02)
    add(IP(src=ATT, dst=VIC) / TCP(sport=sp, dport=22, flags="FA"), t + 0.5)
    add(IP(src=VIC, dst=ATT) / TCP(sport=22, dport=sp, flags="FA"), t + 0.501)
    t += 1.0
wrpcap("data/synthetic_attacks.pcap", pkts)
print("wrote data/synthetic_attacks.pcap with", len(pkts), "packets")
