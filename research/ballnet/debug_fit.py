"""Short optimisation probes: does the network start learning under a given setting?"""
import sys, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .data import Windows, load_clips
from .model import BallNet, quality_focal_loss

def probe(name, bias, lr, warmup, clip, steps=500):
    torch.manual_seed(0)
    device = torch.device("cuda")
    model = BallNet().to(device).to(memory_format=torch.channels_last)
    if bias is not None:
        torch.nn.init.constant_(model.head.bias, bias)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    loader = DataLoader(Windows(load_clips(Path(sys.argv[1]), [1, 7]), augment=True), batch_size=16, shuffle=True, drop_last=True, num_workers=20)
    step, trace = 0, []
    while step < steps:
        for x, t in loader:
            x, t = x.to(device).contiguous(memory_format=torch.channels_last), t.to(device)
            for group in opt.param_groups:
                group["lr"] = lr * min(1., (step + 1) / warmup)
            with torch.autocast("cuda"):
                logits = model(x)
            loss = quality_focal_loss(logits, t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt); scaler.update(); step += 1
            if step % 50 == 0:
                p = logits.float().sigmoid()
                hit = (p * t).sum() / t.sum().clamp(min=1)      # mean probability on ball pixels
                trace.append(f"{step}:{loss.item():.5f}/hit{hit.item():.2f}/max{p.max().item():.2f}/g{norm.item():.1e}")
            if step >= steps:
                break
    print(name, " ".join(trace), flush=True)

if __name__ == "__main__":
    probe("D small-head bias-4 lr1e-3 warm300 clip1", -4., 1e-3, 300, 1., steps=1500)
