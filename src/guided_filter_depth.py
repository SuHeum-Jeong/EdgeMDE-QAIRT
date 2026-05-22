from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


INTERPOLATION_METHODS = {
    "area": cv2.INTER_AREA,
    "cubic": cv2.INTER_CUBIC,
    "linear": cv2.INTER_LINEAR,
    "nearest": cv2.INTER_NEAREST,
    "lanczos": cv2.INTER_LANCZOS4,
}

COLORMAPS = {
    "magma": cv2.COLORMAP_MAGMA,
    "inferno": cv2.COLORMAP_INFERNO,
    "turbo": cv2.COLORMAP_TURBO,
    "viridis": cv2.COLORMAP_VIRIDIS,
}


def load_depth_raw(path: Path, height: int, width: int) -> np.ndarray:
    depth = np.fromfile(path, dtype=np.float32)
    expected = height * width
    if depth.size != expected:
        raise ValueError(
            f"Depth raw size mismatch: got {depth.size}, expected {expected} "
            f"for {height}x{width}"
        )
    return depth.reshape(height, width)


def box_filter(image: np.ndarray, radius: int) -> np.ndarray:
    kernel_size = 2 * radius + 1
    return cv2.boxFilter(
        image,
        ddepth=-1,
        ksize=(kernel_size, kernel_size),
        normalize=True,
        borderType=cv2.BORDER_REFLECT101,
    )


def guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    mean_i = box_filter(guide, radius)
    mean_p = box_filter(src, radius)
    corr_i = box_filter(guide * guide, radius)
    corr_ip = box_filter(guide * src, radius)

    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = box_filter(a, radius)
    mean_b = box_filter(b, radius)
    return mean_a * guide + mean_b


def guided_filter_rgb(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    mean_i = box_filter(guide, radius)
    mean_p = box_filter(src, radius)

    cov_ip = np.empty((*src.shape, 3), dtype=np.float32)
    for c in range(3):
        corr_ip = box_filter(guide[..., c] * src, radius)
        cov_ip[..., c] = corr_ip - mean_i[..., c] * mean_p

    sigma = np.empty((*src.shape, 3, 3), dtype=np.float32)
    for c1 in range(3):
        for c2 in range(3):
            corr_ij = box_filter(guide[..., c1] * guide[..., c2], radius)
            sigma[..., c1, c2] = corr_ij - mean_i[..., c1] * mean_i[..., c2]
    sigma += np.eye(3, dtype=np.float32) * eps

    a = np.linalg.solve(sigma, cov_ip[..., None])[..., 0]
    b = mean_p - np.sum(a * mean_i, axis=2)

    mean_a = box_filter(a, radius)
    mean_b = box_filter(b, radius)
    return np.sum(mean_a * guide, axis=2) + mean_b


def normalize_to_uint8(depth: np.ndarray) -> np.ndarray:
    depth_min = float(np.min(depth))
    depth_max = float(np.max(depth))
    return ((depth - depth_min) / (depth_max - depth_min + 1e-6) * 255).astype(np.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upscale a low-resolution depth raw with guided filtering."
    )
    parser.add_argument("--depth-raw", type=Path, required=True, help="Low-resolution depth .raw path")
    parser.add_argument("--guide-image", type=Path, required=True, help="High-resolution RGB guidance image")
    parser.add_argument("--low-res", type=int, default=70, help="Low-resolution depth width/height")
    parser.add_argument("--low-height", type=int, help="Low-resolution depth height. Overrides --low-res.")
    parser.add_argument("--low-width", type=int, help="Low-resolution depth width. Overrides --low-res.")
    parser.add_argument("--out-res", type=int, default=518, help="Output width/height")
    parser.add_argument("--radius", type=int, default=8, help="Guided filter radius on the output grid")
    parser.add_argument("--eps", type=float, default=1e-3, help="Guided filter regularization")
    parser.add_argument(
        "--depth-interpolation",
        choices=INTERPOLATION_METHODS.keys(),
        default="linear",
        help="Interpolation used to upsample the low-resolution depth before filtering",
    )
    parser.add_argument(
        "--guide-interpolation",
        choices=INTERPOLATION_METHODS.keys(),
        default="area",
        help="Interpolation used to resize the guide image to the output grid",
    )
    parser.add_argument(
        "--guide-mode",
        choices=("gray", "rgb"),
        default="gray",
        help="Use grayscale or full RGB guidance",
    )
    parser.add_argument(
        "--colormap",
        choices=COLORMAPS.keys(),
        default="magma",
        help="Colormap for the optional PNG visualization",
    )
    parser.add_argument("--output-raw", type=Path, required=True, help="Output float32 depth .raw path")
    parser.add_argument("--output-png", type=Path, help="Optional colorized visualization path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    low_height = args.low_height if args.low_height is not None else args.low_res
    low_width = args.low_width if args.low_width is not None else args.low_res
    low_depth = load_depth_raw(args.depth_raw, low_height, low_width)
    depth_up = cv2.resize(
        low_depth,
        (args.out_res, args.out_res),
        interpolation=INTERPOLATION_METHODS[args.depth_interpolation],
    ).astype(np.float32)

    guide_bgr = cv2.imread(str(args.guide_image), cv2.IMREAD_COLOR)
    if guide_bgr is None:
        raise FileNotFoundError(f"Failed to read guidance image: {args.guide_image}")
    guide_bgr = cv2.resize(
        guide_bgr,
        (args.out_res, args.out_res),
        interpolation=INTERPOLATION_METHODS[args.guide_interpolation],
    )

    if args.guide_mode == "gray":
        guide = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        refined = guided_filter_gray(guide, depth_up, args.radius, args.eps)
    else:
        guide = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        refined = guided_filter_rgb(guide, depth_up, args.radius, args.eps)

    refined = refined.astype(np.float32)
    args.output_raw.parent.mkdir(parents=True, exist_ok=True)
    refined.tofile(args.output_raw)

    if args.output_png is not None:
        args.output_png.parent.mkdir(parents=True, exist_ok=True)
        depth_uint8 = normalize_to_uint8(refined)
        color_depth = cv2.applyColorMap(depth_uint8, COLORMAPS[args.colormap])
        cv2.imwrite(str(args.output_png), color_depth)

    print(f"Low depth    : {args.depth_raw} ({low_height}x{low_width})")
    print(f"Guide image  : {args.guide_image} -> {args.out_res}x{args.out_res}")
    print(f"Guide mode   : {args.guide_mode}")
    print(f"Radius / eps : {args.radius} / {args.eps}")
    print(f"Interpolation: depth={args.depth_interpolation}, guide={args.guide_interpolation}")
    print(f"Output raw   : {args.output_raw}")
    if args.output_png is not None:
        print(f"Output png   : {args.output_png}")


if __name__ == "__main__":
    main()
