"""Recompute XL design estimates. No GPU, model weights or external packages needed."""
import argparse
import json
from pathlib import Path


def ceildiv(n, d):
    return (n + d - 1) // d


def estimate(cfg, frames, height, width):
    v, m = cfg["video"], cfg["transformer"]
    if min(frames, height, width) < 1:
        raise ValueError("All input dimensions must be positive")
    d, heads = m["hidden_size"], m["num_heads"]
    if d != heads * m["head_dim"] or sum(m["rope_axes"]) != m["head_dim"]:
        raise ValueError("Inconsistent attention dimensions")
    pt, ph, pw = m["patch_size"]
    tz = 1 + ceildiv(frames - 1, v["temporal_stride"])
    hz = ceildiv(height, v["spatial_stride"])
    wz = ceildiv(width, v["spatial_stride"])
    grid = [ceildiv(tz, pt), ceildiv(hz, ph), ceildiv(wz, pw)]
    nv = grid[0] * grid[1] * grid[2]
    n = nv + cfg["text"]["max_tokens"]
    layers = m["num_layers"]
    weights = layers * m["streams"] * (4*d*d + 3*d*m["ffn_hidden_size"])
    p = cfg["training"]["trainable_parameter_estimate"]
    return {
        "latent_thw": [tz, hz, wz],
        "patch_grid_thw": grid,
        "video_tokens": nv,
        "joint_tokens": n,
        "transformer_linear_weights": weights,
        "qk_av_forward_tflops": round(4*n*n*d*layers / 1e12, 3),
        "one_explicit_bf16_score_matrix_gib": round(2*heads*n*n / 2**30, 3),
        "estimated_bf16_fp32_adamw_static_gib": round(16*p / 2**30, 3),
        "ideal_4bit_payload_gib_without_scales": round(p / 2 / 2**30, 3),
    }


def main():
    config = Path(__file__).resolve().parents[1] / "configs" / "xl.json"
    cfg = json.loads(config.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "height", "width"):
        parser.add_argument("--" + name, type=int, default=cfg["video"][name])
    args = parser.parse_args()
    print(json.dumps(estimate(cfg, **vars(args)), indent=2))


if __name__ == "__main__":
    main()
