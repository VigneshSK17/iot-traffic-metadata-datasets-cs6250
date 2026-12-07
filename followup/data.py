"""Explicit traffic features, product groups, and leakage-aware split manifests."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import train_test_split


COMPACT = ['total_packets', 'total_bytes', 'avg_packet_size', 'gap_seconds']
UNSW_RICH = [
    'flow_duration_ms', 'srcNumPackets', 'dstNumPackets', 'srcPayloadSize',
    'dstPayloadSize', 'srcAvgPayloadSize', 'dstAvgPayloadSize',
    'srcMaxPayloadSize', 'dstMaxPayloadSize', 'srcStdDevPayloadSize',
    'dstStdDevPayloadSize', 'srcAvgInterarrivalTime', 'dstAvgInterarrivalTime',
    'avgInterarrivalTime', 'srcStdDevInterarrivalTime',
    'dstStdDevInterarrivalTime', 'stdDevInterarrivalTime',
    'src_packet_fraction', 'src_byte_fraction',
]
CIC_RICH = [
    'flow_duration_ms', 'out_packets', 'in_packets', 'out_bytes', 'in_bytes',
    'out_size_mean', 'out_size_std', 'out_size_max', 'in_size_mean',
    'in_size_std', 'in_size_max', 'out_iat_mean', 'out_iat_std',
    'in_iat_mean', 'in_iat_std', 'out_packet_fraction', 'out_byte_fraction',
    'out_initial_window', 'in_initial_window', 'out_initial_header', 'in_initial_header',
]
CATEGORICAL = ['transport_protocol', 'src_service', 'dst_service']
PRODUCT_OVERRIDES = {
    'cic_echodot1': 'cic_echodot', 'cic_echodot2': 'cic_echodot',
    'cic_echodot3': 'cic_echodot', 'cic_teckin1': 'cic_teckin',
    'cic_teckin2': 'cic_teckin', 'cic_yutron1': 'cic_yutron',
    'cic_yutron2': 'cic_yutron',
}


def checksum(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + '\n')


def service(port):
    if pd.isna(port) or port < 0:
        return 'missing'
    return str(int(port)) if port < 1024 else ('registered' if port < 49152 else 'ephemeral')


def normalize(frame, dataset, original_labels=False):
    frame = frame.copy()
    frame['category'] = frame['device_type']
    if not original_labels:
        frame['category'] = frame['category'].replace({'IP Camera': 'Camera', 'Smart Camera': 'Camera'})
    frame['product_group'] = frame['device_id'].map(lambda x: PRODUCT_OVERRIDES.get(x, x))
    frame['timestamp'] = pd.to_datetime(frame['timestamp'], utc=True, errors='coerce')
    if 'end_time' not in frame:
        if dataset == 'cic_legacy':
            frame['end_time'] = pd.to_datetime((frame['epoch_timestamp'] * 1e6).round(), unit='us', utc=True)
        else:
            seconds = frame['timestamp'].astype('datetime64[ns, UTC]').astype('int64') / 1e9
            seconds += frame['flow_duration_ms'].clip(lower=0).fillna(0) / 1000
            frame['end_time'] = pd.to_datetime((seconds * 1e6).round(), unit='us', utc=True, errors='coerce')
    else:
        frame['end_time'] = pd.to_datetime(frame['end_time'], utc=True)
    if 'capture_id' not in frame:
        frame['capture_id'] = frame.get('source_file', pd.Series('unsw_continuous', index=frame.index))
    if 'record_id' not in frame:
        frame['record_id'] = [f'{dataset}:{i}' for i in range(len(frame))]
    for col in ['src_port', 'dst_port']:
        frame[col.replace('port', 'service')] = frame[col].map(service)
    if dataset == 'unsw':
        for prefix, a, b in [('src_packet', 'srcNumPackets', 'dstNumPackets'),
                             ('src_byte', 'srcPayloadSize', 'dstPayloadSize')]:
            total = frame[a] + frame[b]
            frame[prefix + '_fraction'] = frame[a].div(total.where(total > 0))
    return frame


def load_data(path, dataset, original_labels=False):
    scan = pl.scan_parquet(path)
    if dataset == 'unsw':
        columns = list(dict.fromkeys([
            'timestamp', 'device_id', 'device_type', 'flow_duration_ms', 'total_packets',
            'total_bytes', 'avg_packet_size', 'src_port', 'dst_port', 'transport_protocol',
            *[c for c in UNSW_RICH if not c.endswith('_fraction')],
        ]))
        frame = scan.select(columns).collect().to_pandas()
    else:
        frame = scan.collect().to_pandas()
    frame = normalize(frame, dataset, original_labels)
    valid = frame['timestamp'].notna() & frame['end_time'].notna()
    if dataset == 'unsw':
        valid &= frame['timestamp'].between(pd.Timestamp('2016-01-01', tz='UTC'),
                                          pd.Timestamp('2018-01-01', tz='UTC'), inclusive='left')
        valid &= frame['end_time'] < pd.Timestamp('2018-01-01', tz='UTC')
    valid &= frame['end_time'] >= frame['timestamp']
    audit = {'source_sha256': checksum(path), 'source_rows': len(frame),
             'invalid_timestamp_or_interval_rows': int((~valid).sum())}
    if dataset == 'unsw':
        audit['field_definitions'] = {
            'source': 'https://datadryad.org/dataset/doi:10.5061/dryad.w0vt4b94b',
            'flowDuration_and_interarrival_units': 'seconds',
            'payload_size_units': 'bytes', 'direction': 'initiator (src) / responder (dst)',
            'cleaned_flow_duration_ms': 'flowDuration * 1000',
        }
    frame = frame.loc[valid].reset_index(drop=True)
    for name in ['device_id', 'device_type', 'category', 'product_group', 'capture_id',
                 'transport_protocol', 'src_service', 'dst_service']:
        frame[name] = frame[name].astype('category')
    if frame['record_id'].duplicated().any():
        raise ValueError('Record identifiers must be unique')
    audit['devices'] = frame[['device_id', 'device_type', 'category', 'product_group']].drop_duplicates().to_dict('records')
    return frame, audit


def temporal_roles(group, proportions):
    times = group['timestamp']
    cutoffs = [times.quantile(q, interpolation='higher') for q in proportions]
    roles = pd.Series('test' if len(cutoffs) == 2 else 'validation', index=group.index)
    roles.loc[times < cutoffs[0]] = 'train'
    if len(cutoffs) == 2:
        roles.loc[(times >= cutoffs[0]) & (times < cutoffs[1])] = 'validation'
    for role, cutoff in zip(['train', 'validation'], cutoffs):
        roles.loc[(roles == role) & (group['end_time'] >= cutoff)] = 'excluded_boundary'
    return roles


def assign_split(frame, protocol, seed):
    counts = frame[['category', 'product_group']].drop_duplicates().groupby('category').size()
    categories = sorted(counts[counts >= 2].index)
    data = frame[frame['category'].isin(categories)].copy()
    excluded_categories = sorted(set(frame['category']) - set(categories))
    if len(categories) < 2:
        raise ValueError('Need at least two categories with two independent products each')
    held_out = {}
    for category in categories:
        products = sorted(data.loc[data['category'] == category, 'product_group'].unique())
        held_out[category] = min(products, key=lambda p: hashlib.sha256(f'{seed}:{p}'.encode()).digest())
    data['split'] = 'excluded_boundary'
    if protocol == 'random':
        train, rest = train_test_split(data.index, test_size=.4, stratify=data['category'], random_state=seed)
        val, test = train_test_split(rest, test_size=.5, stratify=data.loc[rest, 'category'], random_state=seed)
        for name, ids in [('train', train), ('validation', val), ('test', test)]:
            data.loc[ids, 'split'] = name
    elif protocol in ('future', 'unseen'):
        is_test = data['product_group'].astype(object) == data['category'].astype(object).map(held_out)
        if protocol == 'unseen':
            data.loc[is_test, 'split'] = 'test'
        remaining = data.loc[~is_test] if protocol == 'unseen' else data
        for _, group in remaining.groupby('device_id', sort=True):
            data.loc[group.index, 'split'] = temporal_roles(group, [.8] if protocol == 'unseen' else [.6, .8])
    else:
        raise ValueError(f'Unknown split protocol: {protocol}')
    excluded = int(data['split'].str.startswith('excluded').sum())
    data = data[data['split'].isin(['train', 'validation', 'test'])].copy()
    for split in ['train', 'validation', 'test']:
        if set(data.loc[data['split'] == split, 'category']) != set(categories):
            raise ValueError(f'{protocol}/{seed}: {split} lacks a declared category')
    if protocol == 'unseen':
        a = set(data.loc[data['split'] != 'test', 'product_group'])
        b = set(data.loc[data['split'] == 'test', 'product_group'])
        if a & b:
            raise ValueError('Product groups overlap')
    manifest = {'protocol': protocol, 'assignment_seed': seed, 'categories': categories,
                'excluded_categories': excluded_categories, 'purged_boundary_records': excluded,
                'held_out_products': held_out if protocol == 'unseen' else {},
                'counts': data.groupby(['split', 'category']).size().unstack(fill_value=0).to_dict('index'),
                'validation_limitation': 'Validation contains known training products; settings fixed in advance.'}
    return data, manifest


def histories(frame, dataset):
    data = frame.sort_values(['split', 'device_id', 'capture_id', 'timestamp', 'record_id'], kind='stable').copy()
    keys = ['split', 'device_id', 'capture_id']
    gaps = data.groupby(keys, sort=False)['timestamp'].diff().dt.total_seconds()
    starts = gaps.isna() | (gaps > (600 if dataset == 'unsw' else 40))
    data['session_id'] = starts.cumsum().to_numpy()
    data['gap_seconds'] = gaps.mask(starts, 0).to_numpy()
    data['context_length'] = data.groupby('session_id', sort=False).cumcount().add(1).clip(upper=20)
    return data.reset_index(drop=True)


def features(frame, dataset, kind):
    if kind in ('legacy', 'no_identifiers'):
        dropped = {'device_id', 'device_name', 'flow_id', 'timestamp', 'ip_src', 'ip_dst', 'category',
                   'product_group', 'session_id', 'context_length', 'gap_seconds'}
        numeric = [c for c in frame.select_dtypes(include=np.number) if c not in dropped]
        if kind == 'no_identifiers':
            numeric = [c for c in numeric if not any(s in c.lower() for s in
                       ('timestamp', 'epoch', 'window_id', 'ip_', '_ip', 'mac', 'flowseq'))]
        return numeric, []
    if kind not in ('compact', 'rich'):
        raise ValueError(f'Unknown feature set: {kind}')
    numeric = list(COMPACT)
    if kind == 'rich':
        numeric += UNSW_RICH if dataset == 'unsw' else CIC_RICH if dataset == 'cic' else ['flow_duration_ms', 'packet_rate']
    missing = set(numeric + CATEGORICAL) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing required features: {sorted(missing)}')
    return list(dict.fromkeys(numeric)), CATEGORICAL
