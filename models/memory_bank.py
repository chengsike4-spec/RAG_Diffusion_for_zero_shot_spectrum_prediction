from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class RetrievalResult:
    r_full: torch.Tensor
    r_proto: torch.Tensor
    similarities: torch.Tensor
    indices: torch.Tensor
    retrieved_full: torch.Tensor
    retrieved_proto: torch.Tensor


def smooth_future(y_fut, time_kernel=3, freq_kernel=9):
    assert y_fut.ndim == 3, 'Expected (B, horizon, feature), got {0}'.format(tuple(y_fut.shape))
    time_kernel = max(1, int(time_kernel))
    freq_kernel = max(1, int(freq_kernel))
    if time_kernel == 1 and freq_kernel == 1:
        return y_fut

    pad_t = time_kernel // 2
    pad_f = freq_kernel // 2
    x = y_fut.unsqueeze(1)
    x = F.pad(x, (pad_f, pad_f, pad_t, pad_t), mode='replicate')
    x = F.avg_pool2d(x, kernel_size=(time_kernel, freq_kernel), stride=1)
    return x.squeeze(1)


class SourceMemoryBank(object):
    def __init__(self, device, proto_time_kernel=3, proto_freq_kernel=9, time_period=1440, time_penalty=0.05):
        self.device = device
        self.proto_time_kernel = int(proto_time_kernel)
        self.proto_freq_kernel = int(proto_freq_kernel)
        self.time_period = int(time_period)
        self.time_penalty = float(time_penalty)
        self.sample_ids = None
        self.loc_ids = None
        self.t_indices = None
        self.histories = None
        self.futures = None
        self.prototypes = None
        self.embeddings = None

    def __len__(self):
        if self.sample_ids is None:
            return 0
        return int(self.sample_ids.shape[0])

    def update(self, sample_ids, loc_ids, t_indices, histories, futures, embeddings, prototypes=None):
        self.sample_ids = sample_ids.to(self.device)
        self.loc_ids = loc_ids.to(self.device)
        self.t_indices = t_indices.to(self.device)
        self.histories = histories.to(dtype=torch.float32, device='cpu')
        self.futures = futures.to(self.device)
        if prototypes is None:
            prototypes = smooth_future(futures, time_kernel=self.proto_time_kernel, freq_kernel=self.proto_freq_kernel)
        self.prototypes = prototypes.to(self.device)
        self.embeddings = F.normalize(embeddings.to(self.device), dim=-1)

    def query(self, query_embeddings, topk, query_sample_ids=None, query_t_indices=None, use_time_filter=False):
        if self.embeddings is None:
            raise RuntimeError('Memory bank is empty. Build it from source-domain samples first.')

        bank_size = int(self.embeddings.shape[0])
        if bank_size == 0:
            raise RuntimeError('Memory bank has zero entries.')

        normalized_queries = F.normalize(query_embeddings, dim=-1)
        similarities = torch.matmul(normalized_queries, self.embeddings.t())

        if query_sample_ids is not None and bank_size > 1:
            same_mask = query_sample_ids.to(self.device).unsqueeze(1) == self.sample_ids.unsqueeze(0)
            similarities = similarities.masked_fill(same_mask, -1e9)

        if use_time_filter and query_t_indices is not None:
            query_phase = (query_t_indices.to(self.device) % self.time_period).unsqueeze(1)
            bank_phase = (self.t_indices % self.time_period).unsqueeze(0)
            phase_delta = (query_phase - bank_phase).abs().float()
            phase_delta = torch.minimum(phase_delta, self.time_period - phase_delta)
            similarities = similarities - self.time_penalty * phase_delta / float(self.time_period)

        if bank_size == 1:
            effective_topk = 1
        else:
            effective_topk = max(1, min(int(topk), bank_size))
        topk_similarities, topk_indices = torch.topk(similarities, k=effective_topk, dim=1)
        weights = torch.softmax(topk_similarities, dim=1)
        retrieved_full = self.futures[topk_indices]
        retrieved_proto = self.prototypes[topk_indices]
        r_full = torch.sum(weights.unsqueeze(-1).unsqueeze(-1) * retrieved_full, dim=1)
        r_proto = torch.sum(weights.unsqueeze(-1).unsqueeze(-1) * retrieved_proto, dim=1)
        return RetrievalResult(
            r_full=r_full,
            r_proto=r_proto,
            similarities=topk_similarities,
            indices=topk_indices,
            retrieved_full=retrieved_full,
            retrieved_proto=retrieved_proto,
        )
