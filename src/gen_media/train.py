import copy
import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from gen_media.data.datasets import cifar10
from gen_media.diffusion.flow_matching import fm_loss, sample_euler
from gen_media.models.dit import DiT

@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1 - decay)


@hydra.main(config_path="../../configs", config_name="train", version_base=None)
def main(cfg: DictConfig):
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev, out = "cuda", HydraConfig.get().runtime.output_dir

    model = DiT(**cfg.model).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    loader = DataLoader(cifar10(cfg.data_root), batch_size=cfg.batch_size, shuffle=True,
                        num_workers=4, drop_last=True, pin_memory=True)
    step = 0

    while step < cfg.steps:
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss = fm_loss(model, x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema_update(ema, model, cfg.ema_decay)
            step += 1

            if step(step % cfg.log_every == 0):
                print(f"step {step} loss {loss.item(): .4f} mem {torch.cuda.max_memory_allocated() / 2**30:.2f}GB")

            if step % cfg.sample_every == 0:
                ys = torch.arange(10, device=dev).repeat_interleave(8)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    imgs = sample_euler(ema, ys, (80, 3, 32, 32), steps=50, cfg=2.0)
                save_image(imgs.float().clamp(-1, 1) * 0.5 + 0.5, f"{out}/sample_{step:07d}.png", nrow=8)
                torch.save({"model": model.state_dict, "ema": ema.state_dict(),
                           "opt": opt.state_dict(), "step":step}, f"{out}/ckpt.pt")

            if step >= cfg.steps:
                break

if __name__ == "__main__":
    main()