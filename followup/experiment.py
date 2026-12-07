"""Run one reproducible follow-up experiment without overwriting previous results."""

import argparse
import importlib.metadata
import time
from pathlib import Path
from functools import partial

import joblib
import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import (assign_split, features, histories, load_data, write_json)


def metrics(actual, predicted, categories):
    if set(actual) != set(categories):
        raise ValueError('Every declared category must have test support')
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=categories, zero_division=0)
    return {'macro_f1': float(f1.mean()), 'accuracy': float(accuracy_score(actual, predicted)),
            'per_category': {c: {'precision': float(p), 'recall': float(r), 'f1': float(f), 'support': int(n)}
                             for c, p, r, f, n in zip(categories, precision, recall, f1, support)},
            'confusion_matrix': confusion_matrix(actual, predicted, labels=categories).tolist()}


def sample_endpoints(frame, split, limit, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for _, group in frame[frame['split'] == split].groupby('category', sort=True):
        indices = group.index.to_numpy()
        selected.extend(rng.choice(indices, limit, replace=False) if limit and len(indices) > limit else indices)
    return np.sort(selected).astype(np.int64)


def transformer(numeric, categorical, pca=False):
    steps = [('imputer', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True))]
    if pca:
        steps.append(('scaler', StandardScaler()))
    parts = [('numeric', Pipeline(steps), numeric)]
    if categorical:
        parts.append(('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical))
    return ColumnTransformer(parts, sparse_threshold=0)


def sanitize(frame, numeric, *, nonnegative=True):
    frame = frame.copy()
    quality = {}
    for name in numeric:
        values = pd.to_numeric(frame[name], errors='coerce')
        invalid = ~np.isfinite(values)
        if nonnegative:
            invalid |= values < 0
        quality[name] = {'missing_or_invalid': int(invalid.sum()),
                         'minimum': float(values[~invalid].min()) if (~invalid).any() else None,
                         'maximum': float(values[~invalid].max()) if (~invalid).any() else None}
        frame[name] = values.mask(invalid).astype(np.float32)
    return frame, quality


def observation_scores(test, probabilities, categories):
    data = test[['record_id', 'device_id', 'capture_id', 'session_id', 'timestamp', 'category']].copy()
    # Wall-clock bins are additionally bounded by split/capture/session membership.
    data['observation_start'] = data['timestamp'].dt.floor('60s')
    probability_columns = [f'probability_{i}' for i in range(len(categories))]
    data[probability_columns] = probabilities
    grouped = data.groupby(['device_id', 'capture_id', 'session_id', 'observation_start'], sort=True, observed=True)
    if (grouped['category'].nunique() != 1).any():
        raise ValueError('Observation crosses categories')
    observed = grouped[probability_columns].mean()
    observed['actual'] = grouped['category'].first()
    observed['record_count'] = grouped.size()
    observed['predicted'] = np.asarray(categories)[observed[probability_columns].to_numpy().argmax(axis=1)]
    return metrics(observed['actual'], observed['predicted'], categories), observed.reset_index()


def history_summary(values, lengths):
    output = []
    for i in range(len(values)):
        window = values[i + 1 - lengths[i]:i + 1]
        output.append(np.concatenate([window.mean(0), window.std(0), window.min(0), window.max(0)]))
    return np.asarray(output, dtype=np.float32)


def neural_probabilities(train, validation, test, train_ids, val_ids, count, model_name, output, epochs=5, width_multiplier=1,
                         learning_rate=.001, weight_decay=0., model_seed=42):
    import torch
    from models.cnn import FlowCNN
    from models.lstm import FlowLSTM, train_model
    from argparse import Namespace

    torch.set_num_threads(4)
    factory = (partial(FlowLSTM, hidden_size=64 * width_multiplier) if model_name == 'lstm'
               else partial(FlowCNN, channels=32 * width_multiplier))
    args = Namespace(seed=model_seed, epochs=epochs, batch_size=256, output=output, cic_reference=None,
                     learning_rate=learning_rate, weight_decay=weight_decay)
    # train_model selects a checkpoint using known-product validation, not test.
    history = train_model(train, validation, train_ids, val_ids, count, 'ordered', args,
                          torch.device('cpu'), model_factory=factory)
    model = factory(train.features.shape[1], count)
    model.load_state_dict(torch.load(output / 'ordered.pt', weights_only=True))
    history['architecture'] = {
        'width_multiplier': width_multiplier,
        'input_features': train.features.shape[1],
        'classes': count,
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'hidden_size' if model_name == 'lstm' else 'channels':
            (64 if model_name == 'lstm' else 32) * width_multiplier,
    }
    model.eval()
    return neural_inference(model, test), history


def neural_inference(model, test):
    import torch
    from models.lstm import make_batch
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(test.labels), 1024):
            endpoints = np.arange(start, min(start + 1024, len(test.labels)))
            values, lengths, _ = make_batch(test, endpoints, None, torch.device('cpu'))
            probabilities.append(torch.softmax(model(values, lengths), 1).numpy())
    return np.concatenate(probabilities)


def run(args, *, neural_runner=neural_probabilities):
    neural_epochs = getattr(args, 'neural_epochs', 5)
    width_multiplier = getattr(args, 'neural_width_multiplier', 1)
    learning_rate = getattr(args, 'neural_learning_rate', .001)
    weight_decay = getattr(args, 'neural_weight_decay', 0.)
    model_seed = getattr(args, 'neural_model_seed', 42)
    history_length = getattr(args, 'neural_history_length', 20)
    if neural_epochs < 1:
        raise ValueError('neural_epochs must be positive')
    if width_multiplier < 1 or (args.model == 'rf' and width_multiplier != 1):
        raise ValueError('neural_width_multiplier must be positive and applies only to neural models')
    if not np.isfinite(learning_rate) or learning_rate <= 0 or not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError('neural learning rate must be positive and weight decay nonnegative')
    if model_seed < 0 or not 1 <= history_length <= 20:
        raise ValueError('neural model seed must be nonnegative and history length between 1 and 20')
    if args.model == 'rf' and (model_seed != 42 or history_length != 20):
        raise ValueError('neural model seed and history length apply only to neural models')
    started = time.monotonic()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    print(f'Loading {args.dataset} / {args.protocol} / {args.features} / {args.model}', flush=True)
    frame, source = load_data(args.input, args.dataset, args.original_labels or args.protocol == 'audit_random')
    if args.protocol == 'audit_random':
        categories = sorted(frame['category'].unique())
        train, test = train_test_split(frame.index, test_size=.2, random_state=42, stratify=frame['category'])
        frame['split'] = 'train'
        frame.loc[test, 'split'] = 'test'
        audit_training_order = frame.loc[train, 'record_id'].to_numpy()
        manifest = {'protocol': args.protocol, 'assignment_seed': 42, 'categories': categories,
                    'note': 'Legacy 80/20 random split, original nine labels; no validation tuning.'}
    else:
        frame, manifest = assign_split(frame, args.protocol, args.seed)
        categories = manifest['categories']
    frame = histories(frame, args.dataset)
    numeric, categorical = features(frame, args.dataset, args.features)
    feature_frame, quality = sanitize(frame[numeric + categorical], numeric,
                                      nonnegative=args.features not in ('legacy', 'no_identifiers'))
    meta = frame[['record_id', 'device_id', 'product_group', 'capture_id', 'timestamp', 'end_time',
                'category', 'split', 'session_id', 'context_length']].copy()
    del frame
    train_ids = sample_endpoints(meta, 'train', 0 if args.protocol == 'audit_random' else 20000, 42)
    if args.protocol == 'audit_random':
        train_ids = pd.Index(meta['record_id']).get_indexer(audit_training_order)
    val_ids = sample_endpoints(meta, 'validation', 4000, 43)
    test_ids = meta.index[meta['split'] == 'test'].to_numpy()
    prep = transformer(numeric, categorical, args.pca or args.model != 'rf')
    write_json(output / 'source.json', source)
    membership = meta[['record_id', 'device_id', 'product_group', 'category', 'split']]
    pl.from_pandas(membership).write_parquet(output / 'membership.parquet')
    manifest['train_endpoint_counts'] = meta.loc[train_ids, 'category'].value_counts().to_dict()
    manifest['validation_endpoint_counts'] = meta.loc[val_ids, 'category'].value_counts().to_dict()
    write_json(output / 'split.json', manifest)
    history = None
    if args.history or args.model != 'rf':
        from models.lstm import Flows
        prep.fit(feature_frame.loc[train_ids])
        transformed = prep.transform(feature_frame).astype(np.float32)
        if args.pca:
            raise ValueError('PCA is a single-record RF comparison')
        if args.model == 'rf':
            transformed = history_summary(transformed, meta['context_length'].to_numpy())
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=4)
            model.fit(transformed[train_ids], meta.loc[train_ids, 'category'])
            probabilities = np.vstack([model.predict_proba(transformed[ids]) for ids in
                                        np.array_split(test_ids, max(1, len(test_ids) // 50000 + 1))])
            joblib.dump({'preprocessing': prep, 'model': model}, output / 'model.joblib')
        else:
            splits = {}
            local_ids = {}
            for split in ['train', 'validation', 'test']:
                ids = meta.index[meta['split'] == split].to_numpy()
                labels = np.searchsorted(categories, meta.loc[ids, 'category'].to_numpy())
                lengths = meta.loc[ids, 'context_length'].to_numpy().clip(max=history_length)
                splits[split] = Flows(transformed[ids], labels, lengths, ids)
                chosen = train_ids if split == 'train' else val_ids
                local_ids[split] = np.searchsorted(ids, chosen) if split != 'test' else np.arange(len(ids))
            probabilities, history = neural_runner(splits['train'], splits['validation'], splits['test'],
                local_ids['train'], local_ids['validation'], len(categories), args.model, output,
                neural_epochs, width_multiplier, learning_rate, weight_decay, model_seed)
            joblib.dump(prep, output / 'preprocessing.joblib')
    else:
        # Preserve the legacy RF's native NaN routing and original bootstrap row order.
        if args.protocol == 'audit_random' and args.features in ('legacy', 'no_identifiers'):
            prep = ColumnTransformer([('numeric', 'passthrough', numeric)])
        steps = [('preprocessing', prep)]
        if args.pca:
            steps.append(('pca', PCA(n_components=.95, svd_solver='full')))
        steps.append(('classifier', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=4)))
        model = Pipeline(steps)
        model.fit(feature_frame.loc[train_ids], meta.loc[train_ids, 'category'])
        probabilities = np.vstack([model.predict_proba(feature_frame.loc[ids]) for ids in
                                    np.array_split(test_ids, max(1, len(test_ids) // 50000 + 1))])
        joblib.dump(model, output / 'model.joblib')
    test = meta.loc[test_ids]
    predicted = np.asarray(categories)[probabilities.argmax(axis=1)]
    record_metrics = metrics(test['category'], predicted, categories)
    observation_metrics, observations = observation_scores(test, probabilities, categories)
    predictions = test[['record_id', 'device_id', 'product_group', 'capture_id', 'session_id', 'timestamp', 'category']].copy()
    predictions = predictions.rename(columns={'category': 'actual'})
    predictions['predicted'] = predicted
    for i, category in enumerate(categories):
        predictions['probability:' + category] = probabilities[:, i]
    pl.from_pandas(predictions).write_parquet(output / 'predictions.parquet')
    pl.from_pandas(observations).write_parquet(output / 'observations.parquet')
    report = {
        'dataset': args.dataset, 'protocol': args.protocol, 'features': args.features,
        'model': args.model, 'pca': args.pca, 'history': args.history or args.model != 'rf',
        'original_labels': args.original_labels, 'assignment_seed': args.seed,
        'model_seed': model_seed, 'numeric_features': numeric, 'categorical_features': categorical,
        'settings': {'rf_trees': 100, 'rf_max_depth': None, 'threads': 4,
                     'train_per_category_limit': 0 if args.protocol == 'audit_random' else 20000,
                     'validation_per_category_limit': 4000, 'history_length': history_length,
                     'neural_epochs': neural_epochs, 'neural_batch_size': 256,
                     'neural_width_multiplier': width_multiplier,
                     'optimizer': 'Adam', 'learning_rate': learning_rate, 'weight_decay': weight_decay,
                     'rf_missing_values': 'native' if args.protocol == 'audit_random' and args.features in ('legacy', 'no_identifiers') else 'training_median_and_indicators'},
        'categories': categories, 'feature_quality': quality, 'record': record_metrics,
        'observation_60s': observation_metrics, 'neural_training': history,
        'seconds': time.monotonic() - started,
        'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'polars', 'scikit-learn', 'torch', 'dpkt']},
        'limitations': ['Exploratory follow-up after inspecting earlier test results.',
                        'Observation scores average probabilities over available records; not fixed-latency packet streaming.',
                        'UNSW directional labels refer to flow source/destination, not verified device-relative direction.',
                        'UNSW payload-byte and CIC IP-byte features have different semantics; no cross-dataset pooling.'],
    }
    if args.model == 'rf':
        classifier = model.named_steps['classifier'] if isinstance(model, Pipeline) else model
        names = model[:-1].get_feature_names_out() if isinstance(model, Pipeline) and not args.pca else None
        if names is not None:
            report['top_features'] = dict(sorted(zip(names, classifier.feature_importances_), key=lambda x: -x[1])[:15])
    write_json(output / 'result.json', report)
    print(f'Finished {output.name}: record F1={record_metrics["macro_f1"]:.4f}, '
          f'observation F1={observation_metrics["macro_f1"]:.4f}', flush=True)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--dataset', choices=['unsw', 'cic', 'cic_legacy'], required=True)
    p.add_argument('--protocol', choices=['random', 'future', 'unseen', 'audit_random'], required=True)
    p.add_argument('--features', choices=['legacy', 'no_identifiers', 'compact', 'rich'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model', choices=['rf', 'cnn', 'lstm'], default='rf')
    p.add_argument('--neural-epochs', type=int, default=5)
    p.add_argument('--neural-width-multiplier', type=int, choices=[1, 2, 4], default=1)
    p.add_argument('--neural-learning-rate', type=float, default=.001)
    p.add_argument('--neural-weight-decay', type=float, default=0.)
    p.add_argument('--neural-model-seed', type=int, default=42,
                   help='Training initialization and minibatch order; --seed controls the data split')
    p.add_argument('--neural-history-length', type=int, choices=range(1, 21), default=20,
                   help='Maximum records including the target; shorter histories retain right padding')
    p.add_argument('--pca', action='store_true')
    p.add_argument('--history', action='store_true')
    p.add_argument('--original-labels', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
