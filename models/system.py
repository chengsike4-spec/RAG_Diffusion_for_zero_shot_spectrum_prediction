import torch
import torch.nn as nn


class BaseResidualSpectrumModel(nn.Module):
    def __init__(
        self,
        encoder,
        invariant_head,
        domain_head,
        base_predictor,
        diffusion_refiner,
        domain_classifier,
        topk,
        use_time_filter,
    ):
        super().__init__()
        self.encoder = encoder
        self.invariant_head = invariant_head
        self.domain_head = domain_head
        self.base_predictor = base_predictor
        self.diffusion_refiner = diffusion_refiner
        self.domain_classifier = domain_classifier
        self.topk = int(topk)
        self.use_time_filter = bool(use_time_filter)

    def encode_history(self, x_his):
        encoded = self.encoder(x_his)
        pooled_embedding = encoded['pooled_embedding']
        hidden_tokens = encoded['hidden_tokens']
        z_inv = self.invariant_head(pooled_embedding)
        z_dom = self.domain_head(pooled_embedding)
        encoded.update({
            'z_inv': z_inv,
            'z_dom': z_dom,
        })
        return encoded

    def retrieve(self, z_inv, memory_bank, sample_ids=None, t_indices=None):
        return memory_bank.query(
            query_embeddings=z_inv,
            topk=self.topk,
            query_sample_ids=sample_ids,
            query_t_indices=t_indices,
            use_time_filter=self.use_time_filter,
        )

    def predict_base(self, x_his, encoded, retrieval_result):
        return self.base_predictor(
            x_his=x_his,
            hidden_tokens=encoded['hidden_tokens'],
            pooled_embedding=encoded['pooled_embedding'],
            z_dom=encoded['z_dom'],
            r_proto=retrieval_result.r_proto,
            r_full=retrieval_result.r_full,
        )

    @torch.no_grad()
    def predict(self, x_his, memory_bank, sample_ids=None, t_indices=None, use_diffusion=True):
        encoded = self.encode_history(x_his)
        retrieval_result = self.retrieve(encoded['z_inv'], memory_bank, sample_ids=sample_ids, t_indices=t_indices)
        base_output = self.predict_base(x_his, encoded, retrieval_result)
        y_base = base_output['y_base']
        if use_diffusion and self.diffusion_refiner is not None:
            residual = self.diffusion_refiner.sample(
                y_base=y_base,
                z_inv=encoded['z_inv'],
                z_dom=encoded['z_dom'],
                r_full=retrieval_result.r_full,
                r_proto=retrieval_result.r_proto,
            )
        else:
            residual = torch.zeros_like(y_base)
        y_final = y_base + residual
        return {
            'encoded': encoded,
            'retrieval': retrieval_result,
            'base_output': base_output,
            'residual': residual,
            'y_base': y_base,
            'y_final': y_final,
        }

    def _unique_trainable_parameters(self, modules):
        seen = set()
        parameters = []
        for module in modules:
            if module is None:
                continue
            for parameter in module.parameters():
                if (not parameter.requires_grad) or id(parameter) in seen:
                    continue
                seen.add(id(parameter))
                parameters.append(parameter)
        return parameters

    def base_trainable_parameters(self):
        return self._unique_trainable_parameters([
            self.encoder,
            self.invariant_head,
            self.domain_head,
            self.base_predictor,
            self.domain_classifier,
        ])

    def diffusion_trainable_parameters(self):
        return self._unique_trainable_parameters([
            self.encoder,
            self.invariant_head,
            self.domain_head,
            self.diffusion_refiner,
            self.domain_classifier,
        ])
