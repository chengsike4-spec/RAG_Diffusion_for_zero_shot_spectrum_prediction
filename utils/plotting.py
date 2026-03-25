from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def _plot_single_prediction_curves(
    target_series,
    prediction_series,
    time_index,
    freq_indices,
    save_path,
    title,
    prediction_label,
    prediction_color,
):
    freq_indices = list(freq_indices)
    figure, axes = plt.subplots(len(freq_indices), 1, figsize=(14, 10), sharex=True)
    if len(freq_indices) == 1:
        axes = [axes]

    for axis, freq_idx in zip(axes, freq_indices):
        axis.plot(time_index, target_series[:, freq_idx], label='GT', linewidth=1.9, color='#1F3B73')
        axis.plot(
            time_index,
            prediction_series[:, freq_idx],
            label=prediction_label,
            linewidth=1.5,
            color=prediction_color,
        )
        axis.set_ylabel('Power')
        axis.set_title('Frequency {0}'.format(freq_idx))
        axis.grid(alpha=0.25)
        axis.legend(loc='upper right')

    axes[-1].set_xlabel('Time Index')
    figure.suptitle(title)
    figure.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=220, bbox_inches='tight')
    plt.close(figure)


def plot_target_curves(target_series, base_series, final_series, time_index, freq_indices, save_path, title):
    freq_indices = list(freq_indices)
    figure, axes = plt.subplots(len(freq_indices), 1, figsize=(14, 10), sharex=True)
    if len(freq_indices) == 1:
        axes = [axes]

    for axis, freq_idx in zip(axes, freq_indices):
        axis.plot(time_index, target_series[:, freq_idx], label='GT', linewidth=1.9, color='#1F3B73')
        axis.plot(time_index, base_series[:, freq_idx], label='Base Prediction', linewidth=1.4, color='#2C8C99')
        axis.plot(time_index, final_series[:, freq_idx], label='Final Prediction', linewidth=1.4, color='#C86B2A')
        axis.set_ylabel('Power')
        axis.set_title('Frequency {0}'.format(freq_idx))
        axis.grid(alpha=0.25)
        axis.legend(loc='upper right')

    axes[-1].set_xlabel('Time Index')
    figure.suptitle(title)
    figure.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=220, bbox_inches='tight')
    plt.close(figure)

    stem = save_path.stem
    suffix = save_path.suffix
    if stem.endswith('_curves'):
        prefix = stem[:-7]
        base_name = '{0}_base_curves{1}'.format(prefix, suffix)
        final_name = '{0}_final_curves{1}'.format(prefix, suffix)
    else:
        base_name = '{0}_base{1}'.format(stem, suffix)
        final_name = '{0}_final{1}'.format(stem, suffix)

    _plot_single_prediction_curves(
        target_series=target_series,
        prediction_series=base_series,
        time_index=time_index,
        freq_indices=freq_indices,
        save_path=save_path.with_name(base_name),
        title='{0} | Base Prediction'.format(title),
        prediction_label='Base Prediction',
        prediction_color='#2C8C99',
    )
    _plot_single_prediction_curves(
        target_series=target_series,
        prediction_series=final_series,
        time_index=time_index,
        freq_indices=freq_indices,
        save_path=save_path.with_name(final_name),
        title='{0} | Final Prediction'.format(title),
        prediction_label='Final Prediction',
        prediction_color='#C86B2A',
    )


def save_heatmap(matrix, save_path, title, cmap='viridis'):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 7))
    image = axis.imshow(matrix, aspect='auto', origin='lower', cmap=cmap)
    axis.set_title(title)
    axis.set_xlabel('Frequency Index')
    axis.set_ylabel('Time')
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(save_path, dpi=240, bbox_inches='tight')
    plt.close(figure)


def plot_target_heatmaps(target_series, base_series, final_series, save_dir, prefix='target'):
    save_dir = Path(save_dir)
    error_series = np.abs(final_series - target_series)
    save_heatmap(target_series, save_dir / '{0}_gt_heatmap.png'.format(prefix), 'GT Heatmap', cmap='viridis')
    save_heatmap(base_series, save_dir / '{0}_base_heatmap.png'.format(prefix), 'Base Prediction Heatmap', cmap='viridis')
    save_heatmap(final_series, save_dir / '{0}_final_heatmap.png'.format(prefix), 'Final Prediction Heatmap', cmap='viridis')
    save_heatmap(error_series, save_dir / '{0}_error_heatmap.png'.format(prefix), 'Absolute Error Heatmap', cmap='magma')
