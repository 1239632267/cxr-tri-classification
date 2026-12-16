# -*- coding: utf-8 -*-
"""Sanity-check the Grad-CAM code path on a toy model with a known answer."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Identity()
        self.classifier = nn.Linear(1, 3)

    def forward(self, x):
        f = self.features(x)                        # (1,1,8,8)
        return self.classifier(f[:, :, 3, 3])


torch.manual_seed(0)
m = Toy().eval()
with torch.no_grad():
    m.classifier.weight.zero_(); m.classifier.bias.zero_()
    m.classifier.weight[1, 0] = 1.0

x = torch.zeros(1, 1, 8, 8)
x[0, 0, 3, 3] = 5.0
x.requires_grad_(True)

feats = []
h = m.features.register_forward_hook(lambda mod, i, o: (feats.append(o.clone()), o.clone())[1])
out = m(x)
h.remove()
target = int(out.argmax(1))
print("pred", target, "logit", round(out[0, target].item(), 3))

f = feats[0]
g = torch.autograd.grad(out[0, target], f)[0]
w = g.mean(dim=(2, 3), keepdim=True)
cam = F.relu((w * f).sum(dim=1))
i = int(torch.argmax(cam[0]))
print("f", tuple(f.shape), "g", tuple(g.shape), "cam", tuple(cam.shape))
print("cam peak cell:", (i // 8, i % 8), "expected (3, 3)")
print("ok" if (i // 8, i % 8) == (3, 3) else "MISMATCH")