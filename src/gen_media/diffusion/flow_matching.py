import torch
import torch.nn.functional as F

def fm_loss(model, x0, y, p_uncond=0.1):
    B = x0.shape[0]
    t = torch.rand(B, device=x0.device)
    noise = torch.randn_like(x0)
    tt = t.view(-1, 1, 1, 1)
    xt = (1 - tt) * x0 + tt * noise
    drop = torch.rand(B, device=x0.device) < p_uncond
    y = torch.where(drop, torch.full_like(y, model.num_classes), y)
    v = model(xt, t, y)
    return F.mse_loss(v.float(), (noise - x0).float())

@torch.no_grad()
def sample_euler(model, y, shape, steps=50, cfg=1.0):
    x = torch.randn(shape, device=y.device)
    ts = torch.linspace(1, 0, steps + 1, device=y.device)
    null = torch.full_like(y, model.num_classes)
    for i in range(steps):
        t = ts[i].expand(shape[0])
        if cfg != 1.0:
            v_c, v_u = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null])).chunk(2)
            v = v_u + cfg * (v_c - v_u)
        else:
            v = model(x, t, y)


        x = x + (ts[i + 1] - ts[i]) * v
    return x