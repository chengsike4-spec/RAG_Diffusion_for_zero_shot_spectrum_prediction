import numpy as np


def compute_window_metrics(pred, target):
    assert pred.shape == target.shape, 'Shape mismatch: {0} vs {1}'.format(pred.shape, target.shape)
    error = pred - target
    mse = np.mean(error ** 2, axis=(1, 2))
    mae = np.mean(np.abs(error), axis=(1, 2))
    rmse = np.sqrt(mse)
    return {
        'MSE': float(mse.mean()),
        'MAE': float(mae.mean()),
        'RMSE': float(rmse.mean()),
    }


def compute_point_metrics(pred, target):
    assert pred.shape == target.shape, 'Shape mismatch: {0} vs {1}'.format(pred.shape, target.shape)
    error = pred - target
    mse = float(np.mean(error ** 2))
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(mse))
    return {'MSE': mse, 'MAE': mae, 'RMSE': rmse}


def stitch_windows(pred_windows, target_windows, future_starts, horizon):
    assert pred_windows.shape == target_windows.shape
    start = int(future_starts.min())
    end = int(future_starts.max()) + int(horizon)
    feature_dim = int(pred_windows.shape[-1])
    total_length = end - start

    pred_sum = np.zeros((total_length, feature_dim), dtype=np.float64)
    target_sum = np.zeros((total_length, feature_dim), dtype=np.float64)
    counts = np.zeros((total_length, 1), dtype=np.float64)

    for pred, target, future_start in zip(pred_windows, target_windows, future_starts):
        offset = int(future_start) - start
        pred_sum[offset: offset + horizon] += pred
        target_sum[offset: offset + horizon] += target
        counts[offset: offset + horizon] += 1.0

    valid = counts.squeeze(-1) > 0
    pred_series = pred_sum[valid] / counts[valid]
    target_series = target_sum[valid] / counts[valid]
    time_index = np.arange(start, end)[valid]
    return pred_series.astype(np.float32), target_series.astype(np.float32), time_index.astype(np.int64)


def compute_grouped_stitched_metrics(pred_windows, target_windows, future_starts, loc_ids, horizon):
    unique_locs = sorted([int(loc_id) for loc_id in np.unique(loc_ids)])
    per_loc_metrics = {}
    per_loc_series = {}
    metric_rows = []

    for loc_id in unique_locs:
        mask = loc_ids == loc_id
        pred_series, target_series, time_index = stitch_windows(
            pred_windows[mask],
            target_windows[mask],
            future_starts[mask],
            horizon,
        )
        metrics = compute_point_metrics(pred_series, target_series)
        per_loc_metrics[str(loc_id)] = metrics
        per_loc_series[int(loc_id)] = {
            'pred': pred_series,
            'target': target_series,
            'time_index': time_index,
        }
        metric_rows.append([metrics['MSE'], metrics['MAE'], metrics['RMSE']])

    metric_rows = np.asarray(metric_rows, dtype=np.float64)
    macro = {
        'MSE': float(metric_rows[:, 0].mean()),
        'MAE': float(metric_rows[:, 1].mean()),
        'RMSE': float(metric_rows[:, 2].mean()),
    }
    return macro, per_loc_metrics, per_loc_series
