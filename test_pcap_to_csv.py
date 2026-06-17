"""
test_pcap_to_csv.py

Lightweight tests for the conversion logic in pcap_to_csv.py.

These don't require scapy or a real .pcap file. Instead, they build minimal
stand-in objects that mimic the exact attributes pcap_to_csv.py reads off a
real scapy packet (pkt.time, pkt[IP].src/dst, pkt[TCP].sport/dport, len(pkt)),
so the conversion logic — protocol labelling, timestamp formatting, row
construction, and which packets get skipped — can be verified without
needing the real library installed.

Run with:
    python test_pcap_to_csv.py
"""

import csv
import os
import tempfile
import unittest

from pcap_to_csv import classify_protocol


class FakeIPLayer:
    def __init__(self, src, dst):
        self.src = src
        self.dst = dst


class FakeTransportLayer:
    def __init__(self, sport, dport):
        self.sport = sport
        self.dport = dport


class FakePacket:
    """
    Mimics just enough of scapy's Packet interface for pcap_to_csv.convert()
    to work on it: `IP in pkt`, `pkt[IP]`, `TCP in pkt` / `UDP in pkt`,
    `pkt[TCP]` / `pkt[UDP]`, `pkt.time`, and `len(pkt)`.
    """
    def __init__(self, ip=None, tcp=None, udp=None, time=0.0, frame_len=64):
        self._ip = ip
        self._tcp = tcp
        self._udp = udp
        self.time = time
        self._frame_len = frame_len

    def __len__(self):
        return self._frame_len

    def __contains__(self, layer):
        if layer is FAKE_IP_MARKER:
            return self._ip is not None
        if layer is FAKE_TCP_MARKER:
            return self._tcp is not None
        if layer is FAKE_UDP_MARKER:
            return self._udp is not None
        return False

    def __getitem__(self, layer):
        if layer is FAKE_IP_MARKER:
            return self._ip
        if layer is FAKE_TCP_MARKER:
            return self._tcp
        if layer is FAKE_UDP_MARKER:
            return self._udp
        raise KeyError(layer)


# Sentinel "layer" markers standing in for scapy's IP/TCP/UDP classes.
FAKE_IP_MARKER = object()
FAKE_TCP_MARKER = object()
FAKE_UDP_MARKER = object()


class TestClassifyProtocol(unittest.TestCase):

    def test_dns_by_destination_port(self):
        self.assertEqual(classify_protocol("UDP", dst_port=53, src_port=51000), "DNS")

    def test_http_by_destination_port(self):
        self.assertEqual(classify_protocol("TCP", dst_port=80, src_port=51000), "HTTP")

    def test_https_by_destination_port(self):
        self.assertEqual(classify_protocol("TCP", dst_port=443, src_port=51000), "HTTPS")

    def test_falls_back_to_transport_label_for_unknown_port(self):
        self.assertEqual(classify_protocol("TCP", dst_port=51000, src_port=22), "TCP")
        self.assertEqual(classify_protocol("UDP", dst_port=51000, src_port=12345), "UDP")

    def test_recognises_well_known_source_port_too(self):
        # A DNS response: server replies FROM port 53 to a high client port.
        self.assertEqual(classify_protocol("UDP", dst_port=51000, src_port=53), "DNS")


class TestConvertLogic(unittest.TestCase):
    """
    Exercises convert()'s packet-by-packet logic directly by temporarily
    monkeypatching the scapy import it relies on, using FakePacket objects
    in place of real scapy packets. This validates the row-construction and
    filtering logic without needing scapy or a real .pcap installed.
    """

    def _run_convert_with_fake_packets(self, fake_packets):
        import pcap_to_csv

        class FakeScapyModule:
            IP = FAKE_IP_MARKER
            TCP = FAKE_TCP_MARKER
            UDP = FAKE_UDP_MARKER

            @staticmethod
            def rdpcap(path):
                return fake_packets

        # Patch the import inside convert() by inserting a fake 'scapy.all'
        # module into sys.modules before convert() tries to import from it.
        import sys
        import types

        fake_scapy_all = types.ModuleType("scapy.all")
        fake_scapy_all.rdpcap = FakeScapyModule.rdpcap
        fake_scapy_all.IP = FAKE_IP_MARKER
        fake_scapy_all.TCP = FAKE_TCP_MARKER
        fake_scapy_all.UDP = FAKE_UDP_MARKER

        fake_scapy = types.ModuleType("scapy")
        fake_scapy.all = fake_scapy_all

        sys.modules["scapy"] = fake_scapy
        sys.modules["scapy.all"] = fake_scapy_all

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp:
            output_path = tmp.name

        try:
            pcap_to_csv.convert("fake_path.pcap", output_path)
            with open(output_path, newline="") as f:
                rows = list(csv.DictReader(f))
            return rows
        finally:
            os.remove(output_path)
            del sys.modules["scapy"]
            del sys.modules["scapy.all"]

    def test_tcp_packet_converted_correctly(self):
        pkt = FakePacket(
            ip=FakeIPLayer(src="192.168.1.10", dst="10.0.0.5"),
            tcp=FakeTransportLayer(sport=51000, dport=443),
            time=1750000000.0,
            frame_len=512,
        )
        rows = self._run_convert_with_fake_packets([pkt])

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["src_ip"], "192.168.1.10")
        self.assertEqual(rows[0]["dst_ip"], "10.0.0.5")
        self.assertEqual(rows[0]["protocol"], "HTTPS")
        self.assertEqual(rows[0]["dst_port"], "443")
        self.assertEqual(rows[0]["length_bytes"], "512")

    def test_udp_dns_packet_converted_correctly(self):
        pkt = FakePacket(
            ip=FakeIPLayer(src="192.168.1.11", dst="192.168.1.1"),
            udp=FakeTransportLayer(sport=51000, dport=53),
            time=1750000001.0,
            frame_len=78,
        )
        rows = self._run_convert_with_fake_packets([pkt])

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["protocol"], "DNS")
        self.assertEqual(rows[0]["dst_port"], "53")

    def test_non_ip_packet_is_skipped(self):
        pkt = FakePacket(ip=None, time=1750000002.0, frame_len=42)  # e.g. ARP
        rows = self._run_convert_with_fake_packets([pkt])
        self.assertEqual(len(rows), 0)

    def test_ip_packet_without_tcp_or_udp_is_skipped(self):
        # e.g. ICMP: has an IP layer but no TCP/UDP transport layer.
        pkt = FakePacket(
            ip=FakeIPLayer(src="192.168.1.12", dst="192.168.1.1"),
            time=1750000003.0,
            frame_len=64,
        )
        rows = self._run_convert_with_fake_packets([pkt])
        self.assertEqual(len(rows), 0)

    def test_rows_sorted_by_timestamp(self):
        pkt_later = FakePacket(
            ip=FakeIPLayer(src="192.168.1.10", dst="10.0.0.5"),
            tcp=FakeTransportLayer(sport=1, dport=80),
            time=1750000010.0,
            frame_len=100,
        )
        pkt_earlier = FakePacket(
            ip=FakeIPLayer(src="192.168.1.11", dst="10.0.0.5"),
            tcp=FakeTransportLayer(sport=1, dport=80),
            time=1750000005.0,
            frame_len=100,
        )
        rows = self._run_convert_with_fake_packets([pkt_later, pkt_earlier])

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["src_ip"], "192.168.1.11")  # earlier timestamp first
        self.assertEqual(rows[1]["src_ip"], "192.168.1.10")

    def test_output_schema_matches_pipeline_expectations(self):
        """
        The whole point of this converter is that its output plugs directly
        into network_analysis.py and rolling_window_detector.py without
        changes. Both expect exactly these columns, in this shape.
        """
        pkt = FakePacket(
            ip=FakeIPLayer(src="192.168.1.10", dst="10.0.0.5"),
            tcp=FakeTransportLayer(sport=51000, dport=443),
            time=1750000000.0,
            frame_len=512,
        )
        rows = self._run_convert_with_fake_packets([pkt])

        expected_columns = {"timestamp", "src_ip", "dst_ip", "protocol", "dst_port", "length_bytes"}
        self.assertEqual(set(rows[0].keys()), expected_columns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
