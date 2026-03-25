import numpy as np
import torch
from torch.utils.data import Dataset


class SpectrumWindowDataset(Dataset):
    def __init__(self, series_by_loc, records, history, horizon, source_locs):
        self.series_by_loc = series_by_loc
        self.records = list(records)
        self.history = int(history)
        self.horizon = int(horizon)
        self.domain_map = {int(loc_id): idx for idx, loc_id in enumerate(source_locs)}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        loc_id = int(record['loc_id'])
        start = int(record['t_index'])
        series = self.series_by_loc[loc_id]
        x_his = series[start: start + self.history]
        y_fut = series[start + self.history: start + self.history + self.horizon]
        assert x_his.shape == (self.history, series.shape[-1])
        assert y_fut.shape == (self.horizon, series.shape[-1])
        return {
            'x_his': torch.from_numpy(np.asarray(x_his, dtype=np.float32).copy()),
            'y_fut': torch.from_numpy(np.asarray(y_fut, dtype=np.float32).copy()),
            'loc_id': torch.tensor(loc_id, dtype=torch.long),
            'domain_label': torch.tensor(self.domain_map.get(loc_id, -1), dtype=torch.long),
            't_index': torch.tensor(start, dtype=torch.long),
            'future_start': torch.tensor(int(record['future_start']), dtype=torch.long),
            'future_end': torch.tensor(int(record['future_end']), dtype=torch.long),
            'sample_id': torch.tensor(int(record['sample_id']), dtype=torch.long),
            'split': record['split'],
        }
