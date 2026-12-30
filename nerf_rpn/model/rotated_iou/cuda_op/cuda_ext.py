import torch
from torch import nn
from torch.autograd import Function
try:
    from . import sort_vertices
except ImportError:
    import sort_vertices

class SortVertices(Function):
    @staticmethod
    def forward(ctx, vertices, mask, num_valid):
        idx = sort_vertices.sort_vertices_forward(vertices, mask, num_valid)
        ctx.mark_non_differentiable(idx)
        return idx

    @staticmethod
    def backward(ctx, gradout):
        return ()

sort_v = SortVertices.apply
