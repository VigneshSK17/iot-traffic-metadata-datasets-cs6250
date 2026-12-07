"""Scientific validity checks for splits, preprocessing, extraction, and scoring."""

import tempfile
import unittest
from pathlib import Path

import dpkt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from followup.data import assign_split, features, histories, normalize
from followup.experiment import history_summary, metrics, observation_scores, sanitize, transformer
from followup.packets import decode_packet, extract_capture
from followup.suite import jobs


MAC = bytes.fromhex('001122334455')
REMOTE = bytes.fromhex('aabbccddeeff')


def packet(outbound=True, tcp=False, flags=0, payload=b'test'):
    transport = (dpkt.tcp.TCP(sport=12345, dport=443, flags=flags, win=4096, off=5, data=payload)
                 if tcp else dpkt.udp.UDP(sport=12345, dport=53, data=payload))
    if not outbound:
        transport.sport, transport.dport = transport.dport, transport.sport
    if not tcp:
        transport.ulen = len(transport)
    ip = dpkt.ip.IP(src=b'\x0a\x00\x00\x01' if outbound else b'\x08\x08\x08\x08',
                    dst=b'\x08\x08\x08\x08' if outbound else b'\x0a\x00\x00\x01',
                    p=6 if tcp else 17, data=transport)
    ip.len = len(ip)
    return bytes(dpkt.ethernet.Ethernet(src=MAC if outbound else REMOTE,
                                      dst=REMOTE if outbound else MAC, type=0x0800, data=ip))


def frame():
    rows = []
    for category in ['Camera', 'Smart Plug']:
        for device in range(3):
            for i in range(30):
                rows.append({'device_id': f'{category}_{device}', 'device_type': category,
                             'timestamp': pd.Timestamp('2020-01-01', tz='UTC') + pd.Timedelta(seconds=i // 2),
                             'flow_duration_ms': 100, 'total_packets': 2, 'total_bytes': 100,
                             'avg_packet_size': 50, 'src_port': 443, 'dst_port': 55000,
                             'transport_protocol': 'TCP', 'capture_id': f'capture_{device}'})
    return normalize(pd.DataFrame(rows), 'cic')


class SplitTests(unittest.TestCase):
    def test_unseen_products_and_categories(self):
        source = frame()
        for col in ['category', 'product_group', 'device_id']:
            source[col] = source[col].astype('category')
        data, manifest = assign_split(source, 'unseen', 42)
        training = data[data['split'] == 'train']
        test = data[data['split'] == 'test']
        self.assertFalse(set(training['product_group']) & set(test['product_group']))
        self.assertEqual(set(training['category']), set(test['category']))
        again, other = assign_split(source, 'unseen', 42)
        pd.testing.assert_frame_equal(data, again)
        self.assertEqual(manifest, other)

    def test_repeated_units_share_product_group(self):
        data = frame().iloc[:2].copy()
        data['device_id'] = ['cic_teckin1', 'cic_teckin2']
        result = normalize(data, 'cic')
        self.assertEqual(result['product_group'].nunique(), 1)

    def test_temporal_ties_and_interval_purge(self):
        data = frame()
        result, _ = assign_split(data, 'future', 42)
        self.assertEqual(result.groupby(['device_id', 'timestamp'])['split'].nunique().max(), 1)
        for _, g in result.groupby('device_id'):
            train, val, test = [g[g['split'] == s] for s in ['train', 'validation', 'test']]
            self.assertLess(train['end_time'].max(), val['timestamp'].min())
            self.assertLess(val['end_time'].max(), test['timestamp'].min())

    def test_empty_category_split_rejected(self):
        data = frame()
        data['timestamp'] = pd.Timestamp('2020-01-01', tz='UTC')
        with self.assertRaisesRegex(ValueError, 'lacks'):
            assign_split(data, 'future', 42)

    def test_history_resets_at_split_device_capture_and_gap(self):
        data, _ = assign_split(frame(), 'future', 42)
        data.loc[data.index[-1], 'timestamp'] += pd.Timedelta(hours=2)
        ordered = histories(data, 'cic')
        for i, row in ordered.iterrows():
            context = ordered.iloc[i + 1 - row['context_length']:i + 1]
            for col in ['device_id', 'capture_id', 'split', 'session_id']:
                self.assertEqual(context[col].nunique(), 1)
        first = ordered.groupby('session_id').head(1)
        self.assertTrue((first['gap_seconds'] == 0).all())


class FeatureTests(unittest.TestCase):
    def test_clean_allowlist(self):
        data = histories(assign_split(frame(), 'random', 42)[0], 'cic')
        data['epoch_timestamp'] = 123
        data['most_freq_d_ip'] = 123
        numeric, categorical = features(data, 'cic', 'compact')
        self.assertNotIn('epoch_timestamp', numeric)
        self.assertNotIn('most_freq_d_ip', numeric)
        self.assertNotIn('device_id', numeric + categorical)

    def test_preprocessor_fits_training_only(self):
        train = pd.DataFrame({'x': [1., 3., np.nan], 'protocol': ['TCP', 'TCP', 'UDP']})
        prep = transformer(['x'], ['protocol'], True).fit(train)
        before = prep.named_transformers_['numeric']['imputer'].statistics_.copy()
        prep.transform(pd.DataFrame({'x': [1e9, np.nan], 'protocol': ['UNSEEN', 'TCP']}))
        np.testing.assert_array_equal(before, prep.named_transformers_['numeric']['imputer'].statistics_)
        self.assertEqual(before[0], 2.)

    def test_service_encoding(self):
        data = frame()
        self.assertEqual(data['src_service'].iloc[0], '443')
        self.assertEqual(data['dst_service'].iloc[0], 'ephemeral')

    def test_legacy_signed_statistics_are_not_missing(self):
        data = pd.DataFrame({'skew': [-2., np.inf, np.nan]})
        clean, _ = sanitize(data, ['skew'], nonnegative=False)
        self.assertEqual(clean['skew'].iloc[0], -2.)
        self.assertTrue(clean['skew'].iloc[1:].isna().all())

    def test_rf_history_uses_only_available_past(self):
        values = np.array([[1.], [3.], [100.], [104.]])
        result = history_summary(values, np.array([1, 2, 1, 2]))
        np.testing.assert_allclose(result[1], [2., 1., 1., 3.])
        np.testing.assert_allclose(result[2], [100., 0., 100., 100.])

    def test_job_names_are_unique_and_neural_models_are_distinct(self):
        matrix = jobs(Path('cic'), Path('unsw'), Path('legacy'))
        names = [job['name'] for job in matrix]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual({job['model'] for job in matrix if 'model' in job}, {'cnn', 'lstm'})


class MetricTests(unittest.TestCase):
    def test_macro_f1_matches_sklearn(self):
        actual, predicted = ['a', 'a', 'b', 'c'], ['a', 'b', 'b', 'b']
        result = metrics(actual, predicted, ['a', 'b', 'c'])
        self.assertAlmostEqual(result['macro_f1'], f1_score(actual, predicted, average='macro'))

    def test_absent_declared_category_is_error(self):
        with self.assertRaisesRegex(ValueError, 'support'):
            metrics(['a'], ['a'], ['a', 'b'])

    def test_observations_never_merge_sessions_or_captures(self):
        data = pd.DataFrame({'record_id': ['1', '2', '3', '4'], 'device_id': ['d'] * 4,
                             'capture_id': ['x', 'x', 'y', 'y'], 'session_id': [1, 2, 3, 3],
                             'timestamp': pd.to_datetime(['2020-01-01'] * 4, utc=True),
                             'category': ['a'] * 4})
        _, observed = observation_scores(data, np.ones((4, 1)), ['a'])
        self.assertEqual(len(observed), 3)
        self.assertEqual(observed['record_count'].sum(), 4)


class PacketTests(unittest.TestCase):
    def extract(self, items):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.pcap'
            with path.open('wb') as source:
                writer = dpkt.pcap.Writer(source)
                for timestamp, raw in items:
                    writer.writepkt(raw, ts=timestamp)
            return extract_capture(path, MAC)

    def test_udp_directions_and_timeout(self):
        records, audit = self.extract([(1, packet()), (2, packet(False)), (62, packet())])
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]['out_packets'], 1)
        self.assertEqual(records[0]['in_packets'], 1)
        self.assertEqual(audit['attributed_tcp_udp_packets'], 3)
        self.assertIsNone(records[0]['out_initial_window'])

    def test_tcp_handshake_and_termination(self):
        records, _ = self.extract([(1, packet(tcp=True, flags=dpkt.tcp.TH_SYN)),
                                   (2, packet(False, tcp=True, flags=dpkt.tcp.TH_SYN | dpkt.tcp.TH_ACK)),
                                   (3, packet(tcp=True, flags=dpkt.tcp.TH_FIN)),
                                   (4, packet(tcp=True, flags=dpkt.tcp.TH_ACK))])
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]['out_initial_window'], 4096)
        self.assertEqual(records[0]['in_initial_header'], 20)
        self.assertIsNone(records[1]['out_initial_window'])

    def test_other_endpoint_and_truncation(self):
        raw = packet().replace(MAC, bytes.fromhex('123456789abc'))
        records, audit = self.extract([(1, raw), (2, b'\x00')])
        self.assertEqual(records, [])
        self.assertEqual(audit['other_endpoint'], 1)
        self.assertEqual(audit['malformed_NeedData'], 1)

    def test_truncated_ip_packet_is_excluded(self):
        value, reason = decode_packet(1, packet(payload=b'x' * 100)[:-50], MAC)
        self.assertIsNone(value)
        self.assertEqual(reason, 'truncated_ip')


if __name__ == '__main__':
    unittest.main()
