import numpy as np
import pandas as pd

from data.dataset import SpectrumWindowDataset
from data.normalizer import LocationNormalizer


NUM_LOCS = 3
FEATURES_PER_LOC = 250


def load_location_series(csv_path, num_locs=NUM_LOCS, features_per_loc=FEATURES_PER_LOC):
    frame = pd.read_csv(csv_path, header=None)
    values = frame.to_numpy(dtype=np.float32)
    expected_features = int(num_locs) * int(features_per_loc)
    if values.ndim != 2 or values.shape[1] != expected_features:
        raise ValueError(
            'Expected CSV shape (*, {0}), but found {1}.'.format(expected_features, values.shape)
        )

    series_by_loc = {}
    for loc_id in range(int(num_locs)):
        start = loc_id * int(features_per_loc)
        end = (loc_id + 1) * int(features_per_loc)
        series_by_loc[int(loc_id)] = values[:, start:end].copy()
    return series_by_loc


def _make_record(sample_id, loc_id, start, history, horizon, split_name):
    return {
        'sample_id': int(sample_id),
        'loc_id': int(loc_id),
        't_index': int(start),
        'future_start': int(start + history),
        'future_end': int(start + history + horizon),
        'split': str(split_name),
    }


def _split_source_starts(starts, eval_stride, use_source_val, source_val_ratio):
    if (not use_source_val) or len(starts) < 20:
        return list(starts), []

    val_count = max(1, int(round(len(starts) * float(source_val_ratio))))
    train_starts = list(starts[:-val_count])
    held_out = list(starts[-val_count:])
    stride = max(1, int(eval_stride))
    val_starts = held_out[::stride]
    if not val_starts:
        val_starts = [held_out[0]]
    return train_starts, val_starts


def build_split_records(
    series_by_loc,
    source_locs,
    target_loc,
    history,
    horizon,
    train_stride,
    eval_stride,
    use_source_val,
    source_val_ratio,
):
    splits = {
        'source_train': [],
        'source_val': [],
        'target_test': [],
    }
    boundaries = {}
    sample_id = 0
    source_locs = [int(loc) for loc in source_locs]
    target_loc = int(target_loc)

    for loc_id, series in series_by_loc.items():
        series_len = int(len(series))
        last_start = series_len - int(history) - int(horizon)
        if last_start < 0:
            raise ValueError(
                'Location {0} is too short for history={1}, horizon={2}.'.format(loc_id, history, horizon)
            )

        boundaries[int(loc_id)] = {
            'series_len': series_len,
            'last_start': last_start,
        }

        if int(loc_id) in source_locs:
            starts = list(range(0, last_start + 1, max(1, int(train_stride))))
            train_starts, val_starts = _split_source_starts(
                starts,
                eval_stride=eval_stride,
                use_source_val=use_source_val,
                source_val_ratio=source_val_ratio,
            )
            boundaries[int(loc_id)]['source_train_windows'] = len(train_starts)
            boundaries[int(loc_id)]['source_val_windows'] = len(val_starts)

            for start in train_starts:
                splits['source_train'].append(
                    _make_record(sample_id, loc_id, start, history, horizon, 'source_train')
                )
                sample_id += 1

            for start in val_starts:
                splits['source_val'].append(
                    _make_record(sample_id, loc_id, start, history, horizon, 'source_val')
                )
                sample_id += 1

        if int(loc_id) == target_loc:
            target_starts = list(range(0, last_start + 1, max(1, int(eval_stride))))
            boundaries[int(loc_id)]['target_test_windows'] = len(target_starts)
            for start in target_starts:
                splits['target_test'].append(
                    _make_record(sample_id, loc_id, start, history, horizon, 'target_test')
                )
                sample_id += 1

    for record in splits['source_train'] + splits['source_val']:
        if int(record['loc_id']) == target_loc:
            raise AssertionError('Target samples leaked into source splits.')
    for record in splits['target_test']:
        if int(record['loc_id']) != target_loc:
            raise AssertionError('Non-target samples leaked into target split.')
    return splits, boundaries


def prepare_data_bundle(
    csv_path,
    source_locs,
    target_loc,
    history,
    horizon,
    train_stride,
    eval_stride,
    norm_type,
    use_source_val,
    source_val_ratio,
):
    source_locs = [int(loc) for loc in source_locs]
    target_loc = int(target_loc)
    if target_loc in source_locs:
        raise ValueError('Target location must not appear in source_locs.')

    raw_series = load_location_series(csv_path)
    split_records, boundaries = build_split_records(
        raw_series,
        source_locs=source_locs,
        target_loc=target_loc,
        history=history,
        horizon=horizon,
        train_stride=train_stride,
        eval_stride=eval_stride,
        use_source_val=use_source_val,
        source_val_ratio=source_val_ratio,
    )

    normalizer = LocationNormalizer(norm_type=norm_type)
    for loc_id, values in raw_series.items():
        # Each location keeps its own scaler. This affects only normalization,
        # not source/target parameter updates or memory construction.
        normalizer.fit(loc_id, values)

    normalized_series = {}
    for loc_id, values in raw_series.items():
        normalized = normalizer.transform(values, loc_id)
        normalized_series[int(loc_id)] = np.asarray(normalized, dtype=np.float32)

    datasets = {}
    for split_name, records in split_records.items():
        datasets[split_name] = SpectrumWindowDataset(
            normalized_series,
            records,
            history=history,
            horizon=horizon,
            source_locs=source_locs,
        )

    metadata = {
        'raw_series': raw_series,
        'normalized_series': normalized_series,
        'records': split_records,
        'boundaries': boundaries,
        'normalizer_fit': 'per-location full series',
    }
    return datasets, normalizer, metadata
