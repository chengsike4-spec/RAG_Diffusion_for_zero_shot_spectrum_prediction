import torch
import torch.nn as nn
from torch.autograd import Function


class GradientReversalFunction(Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x, lambda_=1.0):
    return GradientReversalFunction.apply(x, lambda_)


class DomainClassifier(nn.Module):
    def __init__(self, input_dim, num_domains):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), int(input_dim)),
            nn.GELU(),
            nn.LayerNorm(int(input_dim)),
            nn.Linear(int(input_dim), int(num_domains)),
        )

    def forward(self, x):
        return self.net(x)
