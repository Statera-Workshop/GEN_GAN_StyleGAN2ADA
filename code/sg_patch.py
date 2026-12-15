"""sg_patch.py - make the StyleGAN2-ADA grid_sample_gradfix work on current PyTorch (2.x).
The original only supports PyTorch 1.7/1.8 and otherwise falls back to F.grid_sample, whose double backward
(needed by the R1 penalty through the ADA augmentation) is not implemented -> "derivative for
aten::grid_sampler_2d_backward is not implemented". This writes a version that calls aten::grid_sampler_2d_backward
with the current signature (output_mask) and supplies its own second derivative, as NVlabs' stylegan3 does."""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "torch_utils" / "ops" / "grid_sample_gradfix.py"
p.write_text('''# patched by Phase1 p1/sg_patch.py for PyTorch 2.x
import torch

enabled = False


def grid_sample(input, grid):
    if enabled:
        return _GridSample2dForward.apply(input, grid)
    return torch.nn.functional.grid_sample(input=input, grid=grid, mode="bilinear", padding_mode="zeros",
                                           align_corners=False)


class _GridSample2dForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, grid):
        out = torch.nn.functional.grid_sample(input=input, grid=grid, mode="bilinear", padding_mode="zeros",
                                              align_corners=False)
        ctx.save_for_backward(input, grid)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input, grid = ctx.saved_tensors
        return _GridSample2dBackward.apply(grad_output, input, grid)


class _GridSample2dBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad_output, input, grid):
        gi, gg = torch.ops.aten.grid_sampler_2d_backward(grad_output, input, grid, 0, 0, False, [True, True])
        ctx.save_for_backward(grid)
        return gi, gg

    @staticmethod
    def backward(ctx, grad2_grad_input, grad2_grad_grid):
        grid, = ctx.saved_tensors
        g = _GridSample2dForward.apply(grad2_grad_input, grid) if ctx.needs_input_grad[0] else None
        return g, None, None
''')
print("patched", p)
