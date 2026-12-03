import os
import subprocess
import sys

SCENARIOS = ["Ueberland", "3Spurig", "NeueMitte", "Spielstrasse"]

MODELS = [
    (
        "82_58",
        "configs/cityscapes/upernet_internimage_t_512x1024_160k_cityscapes.py",
        "ckpts/upernet_internimage_t_512x1024_160k_cityscapes.pth",
    ),
    (
        "83_68",
        "configs/cityscapes/upernet_internimage_l_512x1024_160k_cityscapes.py",
        "ckpts/upernet_internimage_l_512x1024_160k_cityscapes.pth",
    ),
    (
        "85_16",
        "configs/cityscapes/segformer_internimage_l_512x1024_160k_mapillary2cityscapes.py",
        "ckpts/segformer_internimage_l_512x1024_160k_mapillary2cityscapes.pth",
    ),
    (
        "86_20",
        "configs/cityscapes/upernet_internimage_xl_512x1024_160k_mapillary2cityscapes.py",
        "ckpts/upernet_internimage_xl_512x1024_160k_mapillary2cityscapes.pth",
    ),
]


def main() -> None:
    for scenario in SCENARIOS:
        input_video = os.path.join("inputs", f"{scenario}.mp4")
        if not os.path.exists(input_video):
            print(f"Skipping missing input video: {input_video}")
            continue
        for miou_tag, config_path, ckpt_path in MODELS:
            output_video = os.path.join("inputs", f"{scenario}InternImage-{miou_tag}.avi")
            subprocess.run(
                [
                    sys.executable,
                    "video_demo.py",
                    input_video,
                    config_path,
                    ckpt_path,
                    "--palette",
                    "cityscapes",
                    "--output-file",
                    output_video,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
