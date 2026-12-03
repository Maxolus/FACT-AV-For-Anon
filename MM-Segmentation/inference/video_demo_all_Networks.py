# Copyright (c) OpenMMLab. All rights reserved.
from argparse import ArgumentParser
from pathlib import Path

import cv2
import torch
from mmengine.model.utils import revert_sync_batchnorm
from mmseg.apis import inference_model, init_model
from mmseg.apis.inference import show_result_pyplot


def extract_filename(path: str) -> str:
    """Extract stem filename across Windows/POSIX separators and any video suffix."""
    stem = Path(str(path).replace("\\", "/")).stem
    if not stem:
        raise ValueError(f"Could not extract video filename stem from {path!r}")
    return stem


NETWORK_SPECS = [
    (
        "OCRNet-81_35",
        "configs/ocrnet/ocrnet_hr48_4xb2-160k_cityscapes-512x1024.py",
        "modelPTHs/ocrnet_hr48_512x1024_160k_cityscapes_20200602_191037-dfbf1b0c.pth",
    ),
    (
        "DeepLabV3+-80_97",
        "configs/deeplabv3plus/deeplabv3plus_r101-d8_4xb2-80k_cityscapes-512x1024.py",
        "modelPTHs/deeplabv3plus_r101-d8_512x1024_80k_cityscapes_20200606_114143-068fcfe9.pth",
    ),
    (
        "DeepLabV3+-80_09",
        "configs/deeplabv3plus/deeplabv3plus_r50-d8_4xb2-80k_cityscapes-512x1024.py",
        "modelPTHs/deeplabv3plus_r50-d8_512x1024_80k_cityscapes_20200606_114049-f9fb496d.pth",
    ),
    (
        "DeepLabV3+-79_09",
        "configs/deeplabv3plus/deeplabv3plus_r101-d16-mg124_4xb2-40k_cityscapes-512x1024.py",
        "modelPTHs/deeplabv3plus_r101-d16-mg124_512x1024_40k_cityscapes_20200908_005644-cf9ce186.pth",
    ),
    (
        "PSPNet-78_22",
        "configs/pspnet/pspnet_r50b-d8_4xb2-80k_cityscapes-512x1024.py",
        "modelPTHs/pspnet_r50b-d8_512x1024_80k_cityscapes_20201225_094315-6344287a.pth",
    ),
    (
        "UPerNet-77_10",
        "configs/upernet/upernet_r50_4xb2-40k_cityscapes-512x1024.py",
        "modelPTHs/upernet_r50_512x1024_40k_cityscapes_20200605_094827-aa54cb54.pth",
    ),
    (
        "DeepLabV3+-76_26",
        "configs/deeplabv3plus/deeplabv3plus_r18-d8_4xb2-80k_cityscapes-769x769.py",
        "modelPTHs/deeplabv3plus_r18-d8_769x769_80k_cityscapes_20201226_083346-f326e06a.pth",
    ),
    (
        "FCN-75_13",
        "configs/fcn/fcn_r101-d8_4xb2-80k_cityscapes-512x1024.py",
        "modelPTHs/fcn_r101-d8_512x1024_80k_cityscapes_20200606_113038-3fb937eb.pth",
    ),
    (
        "PSPNet-74_09",
        "configs/pspnet/pspnet_r50-d32_rsb_4xb2-adamw-80k_cityscapes-512x1024.py",
        "modelPTHs/pspnet_r50-d32_rsb-pretrain_512x1024_adamw_80k_cityscapes_20220316_141229-dd9c9610.pth",
    ),
    (
        "FCN-73_61",
        "configs/fcn/fcn_r50-d8_4xb2-80k_cityscapes-512x1024.py",
        "modelPTHs/fcn_r50-d8_512x1024_80k_cityscapes_20200606_113019-03aa804d.pth",
    ),
    (
        "FCN-72_25",
        "configs/fcn/fcn_r50-d8_4xb2-40k_cityscapes-512x1024.py",
        "modelPTHs/fcn_r50-d8_512x1024_40k_cityscapes_20200604_192608-efe53f0d.pth",
    ),
    (
        "FCN-71_11",
        "configs/fcn/fcn_r18-d8_4xb2-80k_cityscapes-512x1024.py",
        "modelPTHs/fcn_r18-d8_512x1024_80k_cityscapes_20201225_021327-6c50f8b4.pth",
    ),
    (
        "MobileNetV2 - PSPNet-70_23",
        "configs/mobilenet_v2/mobilenet-v2-d8_pspnet_4xb2-80k_cityscapes-512x1024.py",
        "modelPTHs/pspnet_m-v2-d8_512x1024_80k_cityscapes_20200825_124817-19e81d51.pth",
    ),
    (
        "LRASPP - MobileNetV3-69_54",
        "configs/mobilenet_v3/mobilenet-v3-d8_lraspp_4xb4-320k_cityscapes-512x1024.py",
        "modelPTHs/lraspp_m-v3-d8_512x1024_320k_cityscapes_20201224_220337-cfe8fb07.pth",
    ),
    (
        "CGNet-68_27",
        "configs/cgnet/cgnet_fcn_4xb8-60k_cityscapes-512x1024.py",
        "modelPTHs/cgnet_512x1024_60k_cityscapes_20201101_110254-124ea03b.pth",
    ),
    (
        "LRASPP - MobileNetV3-67_87",
        "configs/mobilenet_v3/mobilenet-v3-d8-scratch_lraspp_4xb4-320k_cityscapes-512x1024.py",
        "modelPTHs/lraspp_m-v3-d8_scratch_512x1024_320k_cityscapes_20201224_220337-9f29cd72.pth",
    ),
]


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("video", help="Video file or webcam id")
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Device used for inference",
    )
    parser.add_argument(
        "--output-fourcc", default="MJPG", type=str, help="Fourcc of the output video"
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
    args = parser.parse_args()

    is_webcam = str(args.video).isdigit()
    video_src = int(args.video) if is_webcam else args.video
    filename = f"webcam_{video_src}" if is_webcam else extract_filename(args.video)

    output_dir = Path("..") / ".." / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx, (tag, rel_cfg, rel_ckpt) in enumerate(NETWORK_SPECS):
        config_path = str(Path("..") / rel_cfg)
        ckpt_candidate = Path("..") / "ckpts" / Path(rel_ckpt).name
        ckpt_path = str(ckpt_candidate if ckpt_candidate.exists() else (Path("..") / rel_ckpt))
        output_path = str(output_dir / f"{filename}{tag}.avi")

        print(ckpt_path)
        print(config_path)

        model = init_model(config_path, ckpt_path, device=args.device)
        if str(args.device).startswith("cpu"):
            model = revert_sync_batchnorm(model)

        cap = cv2.VideoCapture(video_src)
        assert cap.isOpened(), f"Failed to open video source: {args.video}"
        input_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        input_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        input_fps = cap.get(cv2.CAP_PROP_FPS)

        fourcc = cv2.VideoWriter_fourcc(*args.output_fourcc)
        output_fps = args.output_fps if args.output_fps > 0 else input_fps
        output_height = args.output_height if args.output_height > 0 else int(input_height)
        output_width = args.output_width if args.output_width > 0 else int(input_width)
        writer = cv2.VideoWriter(
            output_path, fourcc, output_fps, (output_width, output_height), True
        )

        try:
            framecount = 0
            videolength = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            while True:
                flag, frame = cap.read()
                if not flag:
                    break
                print(
                    f"Progress Video: [{idx + 1}/{len(NETWORK_SPECS)}] Frame: [{framecount}/{videolength}]"
                )
                framecount += 1

                result = inference_model(model, frame)
                draw_img = show_result_pyplot(
                    model, frame, result, opacity=args.opacity, show=False
                )

                if draw_img.shape[0] != output_height or draw_img.shape[1] != output_width:
                    draw_img = cv2.resize(draw_img, (output_width, output_height))
                writer.write(draw_img)
        finally:
            writer.release()
            cap.release()


if __name__ == "__main__":
    main()
