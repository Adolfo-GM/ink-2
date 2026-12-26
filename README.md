# ink-2

Compact 2x and 4x anime super-resolution in PyTorch. `ink-2` has **705,775 parameters** (1.43 MB in FP16) and fine-tunes the `ink-1` backbone with full-image overlapping tile coverage for crisp linework and detail recovery across arbitrary image resolutions.

![A 32 × 24 eye crop beside the 2× and 4× Ink-2 outputs](examples/upscale_eye_comparison.png)

Iris-2 generated the source at its native 448 × 672 resolution with upscaling disabled. We downsampled it to 112 × 168 and cropped a single [32 × 24 eye](examples/eye.png). Ink-2 processed that crop independently at [2×](examples/eye-2x.png) and [4×](examples/eye-4x.png). The panels use the same display size so you can compare the pixels.

## Summary

| Model | Parameters | Precision | Weight Size | 4x PSNR | 2x PSNR |
|---|---:|---|---:|---:|---:|
| ink-1 (base) | 705,775 | FP16 | 1.43 MB | 31.613 dB | 36.535 dB |
| **ink-2** | **705,775** | **FP16** | **1.43 MB** | **31.959 dB** | **36.889 dB** |

## Quickstart

```sh
python -m pip install -r requirements.txt
python upscale.py examples/eye.png output-2x.png --size 2x --device cpu
python upscale.py examples/eye.png output-4x.png --size 4x --device cpu
```

## Training

Fine-tune from base weights with 100% full-image overlapping tile coverage (flips, 90-degree rotations, and multi-kernel degradation):

```sh
python finetune_ink2.py --base /path/to/ink-1-base.pt --data /path/to/images --epochs 15 --batch 16
```

## License

Apache License 2.0. Copyright 2026 Adolfo GM. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
