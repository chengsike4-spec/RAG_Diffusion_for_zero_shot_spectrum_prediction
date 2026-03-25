from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class LocationNormalizer:
    norm_type: str = 'zscore'
    eps: float = 1e-6
    stats: dict = field(default_factory=dict)

    def fit(self, loc_id, values):
        values = np.asarray(values, dtype=np.float32)
        assert values.ndim == 2, 'Expected 2D array, got {0}'.format(values.shape)
        if self.norm_type == 'zscore':
            center = values.mean(axis=0)
            scale = values.std(axis=0)
        elif self.norm_type == 'robust':
            center = np.median(values, axis=0)
            q75 = np.percentile(values, 75, axis=0)
            q25 = np.percentile(values, 25, axis=0)
            scale = q75 - q25
        else:
            raise ValueError('Unsupported norm_type: {0}'.format(self.norm_type))

        scale = np.where(scale < self.eps, 1.0, scale)
        self.stats[int(loc_id)] = {
            'center': center.astype(np.float32),
            'scale': scale.astype(np.float32),
        }

    def _backend_stats(self, loc_id, array):
        loc_id = int(loc_id)
        if loc_id not in self.stats:
            raise KeyError('Normalizer statistics for loc {0} are missing.'.format(loc_id))
        center = self.stats[loc_id]['center']
        scale = self.stats[loc_id]['scale']
        if isinstance(array, torch.Tensor):
            center = torch.as_tensor(center, device=array.device, dtype=array.dtype)
            scale = torch.as_tensor(scale, device=array.device, dtype=array.dtype)
        return center, scale

    def transform(self, array, loc_id):
        center, scale = self._backend_stats(loc_id, array)
        return (array - center) / scale

    def inverse_transform(self, array, loc_id):
        center, scale = self._backend_stats(loc_id, array)
        return array * scale + center

    def inverse_transform_loc(self, array, loc_id):
        return self.inverse_transform(array, loc_id)

    def to_dict(self):
        payload = {}
        for loc_id, values in self.stats.items():
            payload[str(loc_id)] = {
                'center': values['center'].tolist(),
                'scale': values['scale'].tolist(),
            }
        return {
            'norm_type': self.norm_type,
            'eps': self.eps,
            'stats': payload,
        }
