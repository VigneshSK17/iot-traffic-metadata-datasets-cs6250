"""Recover device-attributed traffic statistics from the local CIC captures."""

import argparse
from collections import Counter
from pathlib import Path
import stat

import dpkt
import numpy as np
import openpyxl
import pandas as pd
import polars as pl

from .data import checksum, write_json


# Folder, inventory name, existing category. No folder alone labels a packet.
DEVICES = {
    'Amazon Echo Dot 1': ('echodot1', 'Amazon Alexa Echo Dot 1', 'Smart Speaker'),
    'Amazon Echo Dot 2': ('echodot2', 'Amazon Alexa Echo Dot 2', 'Smart Speaker'),
    'Amazon Echo Spot': ('echospot', 'Amazon Alexa Echo Spot', 'Smart Speaker'),
    'Amazon Echo Studio': ('echostudio', 'Amazon Alexa Echo Studio', 'Smart Speaker'),
    'Google Nest Mini': ('nestmini', 'Google Nest Mini', 'Smart Speaker'),
    'Sonos One Speaker': ('sonosone', 'Sonos One Speaker', 'Smart Speaker'),
    'Amcrest': ('amcrestcam', 'AMCREST WiFi Camera', 'IP Camera'),
    'Arlo Basestation Camera': ('arlobasestationcam', 'Arlo Base Station', 'Smart Hub'),
    'ArloQ Camera': ('arloqcam', 'Arlo Q Camera', 'Smart Camera'),
    'Borun Camera': ('boruncam', 'Borun/Sichuan-AI Camera', 'IP Camera'),
    'DLink Camera': ('dlinkcam', 'DCS8000LHA1 D-Link Mini Camera', 'IP Camera'),
    'HeimVision Camera': ('heimvisioncam', 'HeimVision Smart WiFi Camera', 'IP Camera'),
    'Home Eye Camera': ('homeeyecam', 'Home Eye Camera', 'IP Camera'),
    'Luohe Camera': ('luohecam', 'Luohe Cam Dog', 'IP Camera'),
    'Nest Camera': ('nestcam', 'Nest Indoor Camera', 'Smart Camera'),
    'Netatmo Camera': ('netatmocam', 'Netatmo Camera', 'Smart Camera'),
    'SimCam': ('simcam', 'SIMCAM 1S (AMPAKTec)', 'Smart Camera'),
    'Amazon Plug': ('amazonplug', 'Amazon Plug', 'Smart Plug'),
    'Atomi Coffee Maker': ('atomicoffeemaker', 'Atomi Coffee Maker', 'Coffee Maker'),
    'Eufy Homebase': ('eufyhomebase', 'Eufy HomeBase 2', 'Smart Hub'),
    'Globe Lamp': ('globelamp', 'Globe Lamp ESP_B1680C', 'Smart Bulb'),
    'HeimVision Lamp': ('heimvisionlamp', 'HeimVision SmartLife Radio/Lamp', 'Smart Bulb'),
    'Philips Hue Bridge': ('philipshue', 'Philips Hue Bridge', 'Smart Bulb'),
    'Roomba Vacuum': ('roomba', 'iRobot Roomba', 'Robot Vacuum'),
    'Smart Board': ('smartboard', 'Smart Board', 'Smart Board'),
    'Tekin Plug 1': ('teckin1', 'Teckin Plug 1', 'Smart Plug'),
    'Tekin Plug 2': ('teckin2', 'Teckin Plug 2', 'Smart Plug'),
    'Yutron Plug 1': ('yutron1', 'Yutron Plug 1', 'Smart Plug'),
    'Yutron Plug 2': ('yutron2', 'Yutron Plug 2', 'Smart Plug'),
}


def inventory(path):
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = {r[1].strip(): r[2].lower() for r in book.active.iter_rows(values_only=True)
            if isinstance(r[1], str) and isinstance(r[2], str) and ':' in r[2]}
    book.close()
    endpoints = {}
    for folder, (device, name, category) in DEVICES.items():
        mac = rows[name]
        if len(bytes.fromhex(mac.replace(':', ''))) != 6:
            raise ValueError(f'Invalid endpoint for {name}')
        endpoints[folder] = {'device_id': 'cic_' + device, 'device_type': category,
                             'inventory_name': name, 'mac': mac}
    return endpoints


def decode_packet(ts, raw, mac):
    eth = dpkt.ethernet.Ethernet(raw)
    if eth.src != mac and eth.dst != mac:
        return None, 'other_endpoint'
    ip = eth.data
    if not isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)):
        return None, 'non_ip'
    if isinstance(ip, dpkt.ip.IP) and len(ip) < ip.len:
        return None, 'truncated_ip'
    if isinstance(ip, dpkt.ip6.IP6) and len(ip) - 40 < ip.plen:
        return None, 'truncated_ip'
    if isinstance(ip, dpkt.ip6.IP6) and 44 in getattr(ip, 'extension_hdrs', {}):
        return None, 'ip_fragment'
    if isinstance(ip, dpkt.ip.IP) and (ip.offset or ip.mf):
        return None, 'ip_fragment'
    transport = ip.data
    if not isinstance(transport, (dpkt.tcp.TCP, dpkt.udp.UDP)):
        return None, 'non_tcp_udp'
    protocol = 'TCP' if isinstance(transport, dpkt.tcp.TCP) else 'UDP'
    outbound = eth.src == mac
    src = (ip.src.hex(), transport.sport)
    dst = (ip.dst.hex(), transport.dport)
    key = (protocol, *sorted((src, dst)))
    device_port = transport.sport if outbound else transport.dport
    remote_port = transport.dport if outbound else transport.sport
    tcp = protocol == 'TCP'
    syn = tcp and bool(transport.flags & dpkt.tcp.TH_SYN)
    return {'timestamp': float(ts), 'key': key, 'outbound': outbound, 'size': len(ip),
            'src_port': device_port, 'dst_port': remote_port, 'protocol': protocol,
            'initial_window': transport.win if syn else None,
            'initial_header': transport.off * 4 if syn else None,
            'opening_syn': syn and not bool(transport.flags & dpkt.tcp.TH_ACK),
            'close': tcp and bool(transport.flags & (dpkt.tcp.TH_FIN | dpkt.tcp.TH_RST))}, None


def summarize(packets):
    packets = sorted(packets, key=lambda p: p['timestamp'])
    start, end = packets[0]['timestamp'], packets[-1]['timestamp']
    sizes = [p['size'] for p in packets]
    result = {'timestamp': start, 'end_time': end, 'flow_duration_ms': (end - start) * 1000,
              'total_packets': len(packets), 'total_bytes': sum(sizes),
              'avg_packet_size': float(np.mean(sizes)),
              'src_port': packets[0]['src_port'], 'dst_port': packets[0]['dst_port'],
              'transport_protocol': packets[0]['protocol']}
    for direction, outbound in [('out', True), ('in', False)]:
        selected = [p for p in packets if p['outbound'] == outbound]
        lengths = [p['size'] for p in selected]
        gaps = np.diff([p['timestamp'] for p in selected])
        opening = next((p for p in selected if p['initial_window'] is not None), None)
        result.update({
            f'{direction}_packets': len(lengths), f'{direction}_bytes': sum(lengths),
            f'{direction}_size_mean': float(np.mean(lengths)) if lengths else None,
            f'{direction}_size_std': float(np.std(lengths)) if lengths else None,
            f'{direction}_size_max': max(lengths) if lengths else None,
            f'{direction}_iat_mean': float(np.mean(gaps)) if len(gaps) else None,
            f'{direction}_iat_std': float(np.std(gaps)) if len(gaps) else None,
            f'{direction}_initial_window': opening['initial_window'] if opening else None,
            f'{direction}_initial_header': opening['initial_header'] if opening else None,
        })
    result['out_packet_fraction'] = result['out_packets'] / len(packets)
    result['out_byte_fraction'] = result['out_bytes'] / sum(sizes)
    return result


def extract_capture(path, mac):
    packets, counts = [], Counter()
    with Path(path).open('rb') as source:
        reader = dpkt.pcap.Reader(source)
        if reader.datalink() != dpkt.pcap.DLT_EN10MB:
            raise ValueError(f'Unsupported link type: {path}')
        for ts, raw in reader:
            counts['packets'] += 1
            try:
                packet, reason = decode_packet(ts, raw, mac)
            except (dpkt.UnpackError, ValueError, IndexError) as error:
                counts['malformed_' + type(error).__name__] += 1
                continue
            if packet is None:
                counts[reason] += 1
            else:
                packets.append(packet)
    packets.sort(key=lambda p: p['timestamp'])
    active, records = {}, []
    for packet in packets:
        key = packet['key']
        current = active.get(key)
        new_connection = packet['opening_syn'] and current and any(not p['opening_syn'] for p in current)
        if current and (packet['timestamp'] - current[0]['timestamp'] >= 60 or new_connection):
            records.append(summarize(active.pop(key)))
        active.setdefault(key, []).append(packet)
        if packet['close']:
            records.append(summarize(active.pop(key)))
    records.extend(summarize(group) for group in active.values())
    counts['attributed_tcp_udp_packets'] = len(packets)
    return sorted(records, key=lambda r: (r['timestamp'], r['src_port'], r['dst_port'])), dict(counts)


def prepare(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    endpoints = inventory(root / 'Device List.xlsx')
    write_json(output / 'endpoints.json', {'inventory_path': str((root / 'Device List.xlsx').resolve()),
               'inventory_sha256': checksum(root / 'Device List.xlsx'), 'devices': endpoints,
               'attribution': 'Only Ethernet frames involving the inventory MAC are eligible.'})
    all_records, captures, seen = [], [], set()
    for number, path in enumerate(sorted(root.rglob('*.pcap')), 1):
        relative = path.relative_to(root)
        parts = relative.parts
        meta = endpoints.get(parts[2]) if len(parts) > 2 else None
        info = path.stat()
        entry = {'capture_id': str(relative), 'bytes': info.st_size}
        if meta is None:
            entry['excluded'] = 'device_not_in_existing_mapping'
        elif getattr(info, 'st_flags', 0) & getattr(stat, 'SF_DATALESS', 0):
            entry['excluded'] = 'cloud_placeholder_not_locally_available'
        else:
            try:
                entry['sha256'] = checksum(path)
                if entry['sha256'] in seen:
                    entry['excluded'] = 'duplicate_capture_content'
                else:
                    seen.add(entry['sha256'])
                    records, counts = extract_capture(path, bytes.fromhex(meta['mac'].replace(':', '')))
                    entry.update(counts)
                    entry['records'] = len(records)
                    if not records:
                        entry['excluded'] = 'no_inventory_endpoint_tcp_udp_packets'
                    for i, record in enumerate(records):
                        record.update(device_id=meta['device_id'], device_type=meta['device_type'],
                                      capture_id=str(relative), activity_phase=parts[0],
                                      record_id=f'cic:{entry["sha256"]}:{i}')
                        all_records.append(record)
            except (TimeoutError, dpkt.NeedData) as error:
                entry['excluded'] = 'unreadable_capture_' + type(error).__name__
        captures.append(entry)
        if number % 100 == 0:
            print(f'Inspected {number} captures, recovered {len(all_records):,} records', flush=True)
    if not all_records:
        raise ValueError('No endpoint-attributed records recovered')
    data = pd.DataFrame(all_records)
    for col in ['timestamp', 'end_time']:
        data[col] = pd.to_datetime(data[col], unit='s', utc=True)
    pl.from_pandas(data).write_parquet(output / 'flows.parquet')
    write_json(output / 'extraction.json', {
        'source_root': str(root.resolve()), 'captures': captures, 'rows': len(data),
        'devices': data['device_id'].nunique(), 'size_unit': 'IP bytes, including IP and transport headers',
        'iat_unit': 'seconds', 'duration_unit': 'milliseconds',
        'limitations': ['Local sources contain power and interaction experiments, not 30-day idle/active captures.',
                       'Cloud placeholders are excluded rather than implicitly downloaded; coverage is partial.',
                       'Ethernet MAC attribution; non-TCP/UDP and IPv4 fragments excluded.',
                       'TCP FIN/RST ends a record; final ACKs may form additional short records.',
                       'Initial TCP fields missing when SYN is absent; no payload inspection.'],
    })
    print(f'Recovered {len(data):,} records from {len(captures)} capture files', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
