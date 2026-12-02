"""Estimate dense optical flow for a MiniWorld CCTV video with RAFT.

The raw output has shape (T - 1, 2, H, W). Channel 0 is horizontal flow
(dx) and channel 1 is vertical flow (dy), both measured in pixels from frame
t to frame t + 1.
"""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import imageio  # type: ignore[import-not-found]
import numpy as np
import torch
from torchvision.models.optical_flow import (
    Raft_Large_Weights,
    Raft_Small_Weights,
    raft_large,
    raft_small,
)
from torchvision.utils import flow_to_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate frame-to-frame optical flow for one CCTV MP4 using RAFT."
    )
    parser.add_argument("--input", type=Path, required=True, help="input CCTV MP4")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("large", "small"), default="large")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device (default: CUDA when available, otherwise CPU)",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="only process the first N frame pairs (useful for a probe)",
    )
    parser.add_argument("--fps", type=float, default=None, help="override output FPS")
    parser.add_argument(
        "--preview-stride",
        type=int,
        default=4,
        help="save a comparison PNG every N flow pairs (0 disables PNGs)",
    )
    return parser.parse_args()


def load_model(name: str, device: torch.device):
    if name == "large":
        weights = Raft_Large_Weights.DEFAULT
        model = raft_large(weights=weights, progress=True)
    else:
        weights = Raft_Small_Weights.DEFAULT
        model = raft_small(weights=weights, progress=True)
    return model.eval().to(device), weights.transforms()


def video_pairs(path: Path) -> tuple[Iterator[tuple[np.ndarray, np.ndarray]], float]:
    reader = imageio.get_reader(path, format="FFMPEG")
    metadata = reader.get_meta_data()
    fps = float(metadata.get("fps", 15.0))

    def iterator():
        frames = iter(reader)
        try:
            previous = next(frames)
        except StopIteration as error:
            reader.close()
            raise RuntimeError(f"Video contains no readable frames: {path}") from error

        try:
            for current in frames:
                yield np.asarray(previous), np.asarray(current)
                previous = current
        finally:
            reader.close()

    return iterator(), fps


def rgb_batch(frames: list[np.ndarray], device: torch.device) -> torch.Tensor:
    array = np.stack(frames, axis=0)
    return torch.from_numpy(array).permute(0, 3, 1, 2).to(device=device)


def write_outputs(
    output_dir: Path,
    flows: list[np.ndarray],
    comparisons: list[np.ndarray],
    flow_frames: list[np.ndarray],
    fps: float,
    preview_stride: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "flow.npy", np.stack(flows).astype(np.float16))

    imageio.mimwrite(
        output_dir / "flow_visualization.mp4",
        flow_frames,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
    )
    imageio.mimwrite(
        output_dir / "comparison.mp4",
        comparisons,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
    )

    if preview_stride > 0:
        frame_dir = output_dir / "frames"
        frame_dir.mkdir(exist_ok=True)
        for index in range(0, len(comparisons), preview_stride):
            imageio.imwrite(frame_dir / f"pair_{index:04d}.png", comparisons[index])


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.max_pairs is not None and args.max_pairs < 1:
        raise ValueError("--max-pairs must be at least 1")

    device = torch.device(args.device)
    model, preprocess = load_model(args.model, device)
    pairs, input_fps = video_pairs(args.input)

    flows: list[np.ndarray] = []
    flow_frames: list[np.ndarray] = []
    comparisons: list[np.ndarray] = []
    pending_previous: list[np.ndarray] = []
    pending_current: list[np.ndarray] = []

    def infer_pending() -> None:
        if not pending_previous:
            return
        previous = rgb_batch(pending_previous, device)
        current = rgb_batch(pending_current, device)
        previous, current = preprocess(previous, current)
        with torch.inference_mode():
            predicted = model(previous, current)[-1]
        visualized = flow_to_image(predicted).permute(0, 2, 3, 1).cpu().numpy()
        predicted_np = predicted.cpu().numpy()
        for frame0, frame1, flow, flow_rgb in zip(
            pending_previous, pending_current, predicted_np, visualized
        ):
            flows.append(flow)
            flow_frames.append(flow_rgb)
            comparisons.append(np.concatenate((frame0, frame1, flow_rgb), axis=1))
        pending_previous.clear()
        pending_current.clear()

    for pair_index, (previous, current) in enumerate(pairs):
        if args.max_pairs is not None and pair_index >= args.max_pairs:
            break
        pending_previous.append(previous)
        pending_current.append(current)
        if len(pending_previous) == args.batch_size:
            infer_pending()
    infer_pending()

    if not flows:
        raise RuntimeError("No frame pairs were processed")

    output_fps = args.fps or input_fps
    write_outputs(
        args.output_dir,
        flows,
        comparisons,
        flow_frames,
        output_fps,
        args.preview_stride,
    )
    metadata = {
        "input": str(args.input.resolve()),
        "model": f"raft_{args.model}",
        "device": str(device),
        "pairs": len(flows),
        "height": int(flows[0].shape[1]),
        "width": int(flows[0].shape[2]),
        "flow_channels": ["dx_pixels", "dy_pixels"],
        "input_fps": input_fps,
        "output_fps": output_fps,
        "raw_dtype": "float16",
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(flows)} flow pairs to {args.output_dir}")


if __name__ == "__main__":
    main()
