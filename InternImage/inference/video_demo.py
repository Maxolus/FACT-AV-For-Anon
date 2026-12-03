# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser
from pathlib import Path

import cv2
import mmcv_custom  # noqa: F401
import mmseg_custom  # noqa: F401
import torch
from mmcv.runner import load_checkpoint
from mmseg.apis import inference_segmentor, init_segmentor
from mmseg.core import get_classes
from mmseg.core.evaluation import get_palette


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("video", help="Video file or webcam id")
    parser.add_argument("config", help="Config file")
    parser.add_argument("checkpoint", help="Checkpoint file")
    parser.add_argument("--out", type=str, default="demo", help="out dir")
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Device used for inference",
    )
    parser.add_argument(
        "--output-fourcc", default="MJPG", type=str, help="Fourcc of the output video"
    )
    parser.add_argument(
        "--palette",
        default="cityscapes",
        choices=["ade20k", "cityscapes", "cocostuff"],
        help="Color palette used for segmentation map",
    )
    parser.add_argument("--output-fps", default=-1, type=int, help="FPS of the output video")
    parser.add_argument(
        "--output-height", default=-1, type=int, help="Frame height of the output video"
    )
    parser.add_argument(
        "--output-width", default=-1, type=int, help="Frame width of the output video"
    )
    parser.add_argument(
        "--opacity",
        type=float,
        default=0.5,
        help="Opacity of painted segmentation map. In (0, 1] range.",
    )
    parser.add_argument("--output-file", default=None, type=str, help="Output video file path")
    args = parser.parse_args()

    model = init_segmentor(args.config, checkpoint=None, device=args.device)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location="cpu")
    if "CLASSES" in checkpoint.get("meta", {}):
        model.CLASSES = checkpoint["meta"]["CLASSES"]
    else:
        model.CLASSES = get_classes(args.palette)

    video_src = int(args.video) if str(args.video).isdigit() else args.video
    cap = cv2.VideoCapture(video_src)
    assert cap.isOpened(), f"Failed to open video source: {args.video}"
    input_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    input_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    input_fps = cap.get(cv2.CAP_PROP_FPS)

    writer = None
    output_height = None
    output_width = None
    if args.output_file is not None:
        Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*args.output_fourcc)
        output_fps = args.output_fps if args.output_fps > 0 else input_fps
        output_height = args.output_height if args.output_height > 0 else int(input_height)
        output_width = args.output_width if args.output_width > 0 else int(input_width)
        writer = cv2.VideoWriter(
            args.output_file, fourcc, output_fps, (output_width, output_height), True
        )

    try:
        framecount = 0
        videolength = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while True:
            flag, frame = cap.read()
            if not flag:
                break
            print(f"Progress: [{framecount}/{videolength}]")
            framecount += 1

            result = inference_segmentor(model, frame)
            draw_img = model.show_result(
                frame, result, palette=get_palette(args.palette), show=False, opacity=args.opacity
            )

            if writer:
                if draw_img.shape[0] != output_height or draw_img.shape[1] != output_width:
                    draw_img = cv2.resize(draw_img, (output_width, output_height))
                writer.write(draw_img)
    finally:
        if writer:
            writer.release()
        cap.release()


if __name__ == "__main__":
    main()
