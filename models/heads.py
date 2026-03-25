import torch.nn as nn


class ProjectionHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(output_dim)),
            nn.GELU(),
            nn.LayerNorm(int(output_dim)),
            nn.Linear(int(output_dim), int(output_dim)),
        )

    def forward(self, x):
        return self.net(x)


class InvariantHead(ProjectionHead):
    pass


class DomainHead(ProjectionHead):
    pass
