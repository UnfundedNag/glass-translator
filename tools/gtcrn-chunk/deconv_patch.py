import torch, torch.nn as nn, torch.nn.functional as F

class DeconvAsConv(nn.Module):
    """nn.ConvTranspose2d with stride (1, s) on the frequency axis, as zero insertion + a regular Conv2d (same math)."""
    def __init__(self, d: nn.ConvTranspose2d):
        super().__init__()
        assert d.stride[0] == 1 and d.padding[0] == 0 and d.kernel_size[0] == 1 and d.dilation == (1, 1) and d.output_padding == (0, 0)
        self.s, self.g = d.stride[1], d.groups
        kw, p = d.kernel_size[1], d.padding[1]
        self.pad = kw - 1 - p
        cin, coutg = d.weight.shape[0], d.weight.shape[1]
        cing = cin // self.g
        w = torch.cat([d.weight[i*cing:(i+1)*cing].transpose(0, 1) for i in range(self.g)], 0).flip(-1)  # (out, in/g, 1, kw)
        self.conv = nn.Conv2d(cin, coutg * self.g, (1, kw), groups=self.g, bias=d.bias is not None)
        with torch.no_grad():
            self.conv.weight.copy_(w)
            if d.bias is not None: self.conv.bias.copy_(d.bias)
    def forward(self, x):
        B, C, T, Fq = x.shape
        if self.s > 1:
            z = [x] + [torch.zeros_like(x)] * (self.s - 1)
            x = torch.stack(z, -1).reshape(B, C, T, Fq * self.s)[..., : (Fq - 1) * self.s + 1]
        return self.conv(F.pad(x, (self.pad, self.pad)))

def replace_deconvs(model):
    n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if type(child) is nn.ConvTranspose2d:
                d = DeconvAsConv(child)
                x = torch.randn(1, child.in_channels, 4, 17)
                with torch.no_grad(): err = (d(x) - child(x)).abs().max().item()
                assert err < 1e-5, (name, cname, err)
                setattr(mod, cname, d); n += 1
    return n
