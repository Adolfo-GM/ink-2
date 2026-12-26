"""Fine-tune Ink-1 into Ink-2 on all images in Models/Data with 100% full-image tile coverage."""
import argparse
import json
import math
import random
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ink.upscaler import Ink


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / "Data"
BASE_WEIGHTS = ROOT / "weights" / "ink-1-base.pt"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_images(data_dir: Path) -> list[tuple[str, torch.Tensor]]:
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No images found in {data_dir}")
    images: list[tuple[str, torch.Tensor]] = []
    for p in paths:
        with Image.open(p) as im:
            arr = np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
            t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # (3, H, W) uint8
            images.append((p.name, t))
    return images


def build_full_coverage_tiles(
    images: list[tuple[str, torch.Tensor]], tile: int = 256, stride: int = 224
) -> list[tuple[int, int, int]]:
    """
    Build a deterministic tile list (img_idx, top, left) that covers 100% of every pixel
    of every image, including right/bottom edges, with overlap.
    """
    tiles: list[tuple[int, int, int]] = []
    for idx, (_, img) in enumerate(images):
        _, h, w = img.shape
        ys = list(range(0, max(1, h - tile + 1), stride))
        if not ys or ys[-1] + tile < h:
            ys.append(max(0, h - tile))
        xs = list(range(0, max(1, w - tile + 1), stride))
        if not xs or xs[-1] + tile < w:
            xs.append(max(0, w - tile))
        for y in ys:
            for x in xs:
                tiles.append((idx, y, x))
    return tiles


def degrade(hr: torch.Tensor) -> torch.Tensor:
    """Ink-1 style 4x degradation (bicubic/box/soft + mild sensor noise)."""
    b = hr.shape[0]
    rand = lambda: torch.rand((b, 1, 1, 1), device=hr.device)
    good = F.interpolate(hr, scale_factor=0.25, mode="bicubic", antialias=True)
    box = F.avg_pool2d(hr, 4)
    soft = F.avg_pool2d(good, 3, stride=1, padding=1, count_include_pad=False)
    x = good.lerp(box, (rand() * 1.65 - 0.6).clamp(0, 1)).lerp(soft, (rand() ** 4) * 0.32)
    x = x + torch.randn_like(x) * (0.012 * rand() ** 3)
    return x.clamp(0.0, 1.0)


def grad_l1(delta: torch.Tensor) -> torch.Tensor:
    x = delta[:, :, :, 1:] - delta[:, :, :, :-1]
    y = delta[:, :, 1:, :] - delta[:, :, :-1, :]
    return 0.5 * (x.abs().mean() + y.abs().mean())


def load_ink_weights(path: Path, device: torch.device) -> tuple[Ink, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck.get("config", dict(c=64, depth=8))
    net = Ink(**cfg)
    state = ck.get("state_dict", ck.get("weights", ck))
    state = {k: v.float() for k, v in state.items()}
    net.load_state_dict(state)
    return net.to(device), ck


def export_ink_fp16(model: Ink, out_path: Path, base_meta: dict, step: int, best: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in base_meta.items() if k not in ("state_dict", "weights")}
    meta.update(
        arch="Ink",
        config=model.config,
        step=step,
        best=round(best, 5),
        finetuned_from="ink-1",
        weights={k: v.detach().cpu().half() for k, v in model.state_dict().items()},
    )
    # Match ink-1 checkpoint key format (weights / state_dict)
    if "state_dict" in base_meta:
        meta["state_dict"] = meta["weights"]
    torch.save(meta, out_path)


@torch.no_grad()
def evaluate_all(
    model: Ink, images: list[tuple[str, torch.Tensor]], device: torch.device
) -> tuple[float, float]:
    """Evaluate 4x and 2x PSNR across all 46 images (divisible-by-4 cropped to exact multiple)."""
    model.eval()
    psnr4s, psnr2s = [], []
    use_amp = device.type == "cuda"
    for _, img_u8 in images:
        _, h, w = img_u8.shape
        h4 = (h // 4) * 4
        w4 = (w // 4) * 4
        hr = img_u8[:, :h4, :w4].to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(0)
        lr = F.interpolate(hr, scale_factor=0.25, mode="bicubic", antialias=True).clamp(0.0, 1.0)
        t2 = F.interpolate(hr, scale_factor=0.5, mode="bicubic", antialias=True).clamp(0.0, 1.0)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            sr4, sr2 = model(lr, aux=True)
        sr4 = sr4.float().clamp(0.0, 1.0)
        sr2 = sr2.float().clamp(0.0, 1.0)
        mse4 = (sr4 - hr)[:, :, 6:-6, 6:-6].square().mean().clamp_min(1e-10)
        mse2 = (sr2 - t2)[:, :, 3:-3, 3:-3].square().mean().clamp_min(1e-10)
        psnr4s.append(float(-10.0 * torch.log10(mse4)))
        psnr2s.append(float(-10.0 * torch.log10(mse2)))
    return float(np.mean(psnr4s)), float(np.mean(psnr2s))


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    images = load_images(Path(args.data))
    tiles = build_full_coverage_tiles(images, tile=args.patch, stride=args.stride)
    print(f"Loaded {len(images)} images -> {len(tiles)} full-coverage {args.patch}x{args.patch} tiles per epoch")

    net, base_meta = load_ink_weights(Path(args.base), device)
    ema = deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-5)

    out_dir = ROOT / "checkpoints"
    weights_dir = ROOT / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    base_p4, base_p2 = evaluate_all(ema, images, device)
    print(f"Baseline Ink-1 | 4x PSNR={base_p4:.3f} dB | 2x PSNR={base_p2:.3f} dB")
    best = base_p4

    total_steps = args.epochs * math.ceil(len(tiles) / args.batch)
    step = 0
    t0 = time.time()
    use_amp = device.type == "cuda"

    for epoch in range(1, args.epochs + 1):
        net.train()
        order = tiles.copy()
        random.shuffle(order)
        ep_losses = []

        for i in range(0, len(order), args.batch):
            batch_spec = order[i : i + args.batch]
            step += 1
            prog = step / max(1, total_steps)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            patches = []
            for img_idx, y, x in batch_spec:
                img = images[img_idx][1]
                p = img[:, y : y + args.patch, x : x + args.patch].to(device=device, dtype=torch.float32).div_(255.0)
                if random.random() < 0.5:
                    p = torch.flip(p, dims=[2])
                if random.random() < 0.5:
                    p = torch.flip(p, dims=[1])
                k = random.randint(0, 3)
                if k:
                    p = torch.rot90(p, k=k, dims=[1, 2])
                patches.append(p)
            hr = torch.stack(patches, dim=0)

            with torch.no_grad():
                low = degrade(hr)
                target2 = F.interpolate(hr, scale_factor=0.5, mode="bicubic", antialias=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                sr, x2 = net(low, aux=True)
            delta = (sr.float() - hr)[:, :, 6:-6, 6:-6]
            mid = (x2.float() - target2)[:, :, 3:-3, 3:-3]
            loss = (
                delta.abs().mean()
                + 0.4 * grad_l1(delta)
                + 0.3 * mid.abs().mean()
                + 0.12 * grad_l1(mid)
                + 0.12 * delta.square().mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.25)
            opt.step()

            ema_decay = min(0.99, 1.0 - 1.0 / (step + 5))
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), net.parameters()):
                    pe.lerp_(p, 1.0 - ema_decay)
            ep_losses.append(float(loss.item()))

        p4, p2 = evaluate_all(ema, images, device)
        elapsed = time.time() - t0
        rec = dict(
            epoch=epoch,
            step=step,
            loss=round(float(np.mean(ep_losses)), 5),
            psnr4=round(p4, 4),
            psnr2=round(p2, 4),
            lr=round(lr, 7),
            elapsed_s=round(elapsed, 1),
        )
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"epoch {epoch:2d}/{args.epochs} (step {step:4d}) | loss={rec['loss']:.4f} | "
            f"4x PSNR={p4:.3f} dB | 2x PSNR={p2:.3f} dB | {elapsed:.1f}s"
        )
        if p4 > best:
            best = p4
            export_ink_fp16(ema, weights_dir / "ink-best.pt", base_meta, step=step, best=best)
            export_ink_fp16(ema, weights_dir / "ink-2-best.pt", base_meta, step=step, best=best)

    torch.save(
        dict(net=net.state_dict(), ema=ema.state_dict(), step=step, best=best),
        out_dir / "last.pt",
    )
    print(f"Done in {time.time() - t0:.1f}s! Baseline 4x={base_p4:.3f} dB -> Best Ink-2 4x={best:.3f} dB")


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune Ink-1 into Ink-2 with 100% full-image tile coverage")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA))
    p.add_argument("--base", type=str, default=str(BASE_WEIGHTS))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patch", type=int, default=256)
    p.add_argument("--stride", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
