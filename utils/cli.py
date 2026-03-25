import argparse

from utils.io import load_yaml


TRUE_VALUES = set(['true', '1', 'yes', 'y', 'on'])
FALSE_VALUES = set(['false', '0', 'no', 'n', 'off'])


def str2bool(value):
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in TRUE_VALUES:
        return True
    if lowered in FALSE_VALUES:
        return False
    raise argparse.ArgumentTypeError('Cannot interpret boolean value: {0}'.format(value))


def load_defaults(config_path):
    return load_yaml(config_path)


def build_train_parser(defaults):
    parser = argparse.ArgumentParser(
        description='Train the cross-domain spectrum forecaster with base predictor and residual diffusion.'
    )
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--csv_path', type=str, default=defaults['csv_path'])
    parser.add_argument('--source_locs', type=int, nargs='+', default=defaults['source_locs'])
    parser.add_argument('--target_loc', type=int, default=defaults['target_loc'])
    parser.add_argument('--history', type=int, default=defaults['history'])
    parser.add_argument('--horizon', type=int, default=defaults['horizon'])
    parser.add_argument('--train_stride', type=int, default=defaults['train_stride'])
    parser.add_argument('--eval_stride', type=int, default=defaults['eval_stride'])
    parser.add_argument('--batch_size', type=int, default=defaults['batch_size'])
    parser.add_argument('--num_workers', type=int, default=defaults['num_workers'])
    parser.add_argument('--epochs_base', type=int, default=defaults['epochs_base'])
    parser.add_argument('--epochs_diff', type=int, default=defaults['epochs_diff'])
    parser.add_argument('--lr_base', type=float, default=defaults['lr_base'])
    parser.add_argument('--lr_diff', type=float, default=defaults['lr_diff'])
    parser.add_argument('--weight_decay', type=float, default=defaults['weight_decay'])
    parser.add_argument('--norm_type', type=str, default=defaults['norm_type'])
    parser.add_argument('--tsfm_name', type=str, default=defaults['tsfm_name'])
    parser.add_argument('--freeze_tsfm', type=str2bool, default=defaults['freeze_tsfm'])
    parser.add_argument('--unfreeze_last_n_layers', type=int, default=defaults['unfreeze_last_n_layers'])
    parser.add_argument('--tsfm_pooling', type=str, choices=['mean', 'last', 'attention'], default=defaults['tsfm_pooling'])
    parser.add_argument('--z_dim', type=int, default=defaults['z_dim'])
    parser.add_argument('--topk', type=int, default=defaults['topk'])
    parser.add_argument('--lambda_adv', type=float, default=defaults['lambda_adv'])
    parser.add_argument('--lambda_diff', type=float, default=defaults['lambda_diff'])
    parser.add_argument('--lambda_smooth', type=float, default=defaults['lambda_smooth'])
    parser.add_argument('--diff_num_steps', type=int, default=defaults['diff_num_steps'])
    parser.add_argument('--device', type=str, default=defaults['device'])
    parser.add_argument('--output_dir', type=str, default=defaults['output_dir'])
    parser.add_argument('--train_base_only', type=str2bool, default=defaults['train_base_only'])
    parser.add_argument(
        '--train_with_residual_diffusion',
        type=str2bool,
        default=defaults['train_with_residual_diffusion'],
    )
    parser.add_argument('--use_source_val', type=str2bool, default=defaults['use_source_val'])
    parser.add_argument('--source_val_ratio', type=float, default=defaults['source_val_ratio'])
    parser.add_argument('--use_time_filter', type=str2bool, default=defaults['use_time_filter'])
    parser.add_argument('--proto_time_kernel', type=int, default=defaults['proto_time_kernel'])
    parser.add_argument('--proto_freq_kernel', type=int, default=defaults['proto_freq_kernel'])
    parser.add_argument('--base_hidden_dim', type=int, default=defaults['base_hidden_dim'])
    parser.add_argument('--diff_hidden_dim', type=int, default=defaults['diff_hidden_dim'])
    parser.add_argument('--plot_freq_indices', type=int, nargs='+', default=defaults['plot_freq_indices'])
    parser.add_argument('--seed', type=int, default=defaults['seed'])
    return parser


def namespace_to_dict(args):
    return vars(args).copy()
