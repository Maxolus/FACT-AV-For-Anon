import csv
import os.path as osp
import random
import string
from pathlib import Path

import cv2
import gradio as gr
import torch

try:
    from mmengine.model.utils import revert_sync_batchnorm
    from mmseg.apis import inference_model, init_model
    from mmseg.apis.inference import show_result_pyplot
except ImportError:
    init_model = None


MMSEG_NETWORKS = {
    "OCRNet / 81,35": (
        "_81_35",
        "configs/ocrnet/ocrnet_hr48_4xb2-160k_cityscapes-512x1024.py",
        "ckpts/ocrnet_hr48_512x1024_160k_cityscapes_20200602_191037-dfbf1b0c.pth",
    ),
    "DeepLabV3+ / 80,97": (
        "_80_97",
        "configs/deeplabv3plus/deeplabv3plus_r101-d8_4xb2-80k_cityscapes-512x1024.py",
        "ckpts/deeplabv3plus_r101-d8_512x1024_80k_cityscapes_20200606_114143-068fcfe9.pth",
    ),
    "DeepLabV3+ / 80,09": (
        "_80_09",
        "configs/deeplabv3plus/deeplabv3plus_r50-d8_4xb2-80k_cityscapes-512x1024.py",
        "ckpts/deeplabv3plus_r50-d8_512x1024_80k_cityscapes_20200606_114049-f9fb496d.pth",
    ),
    "DeepLabV3+ / 79,09": (
        "_79_09",
        "configs/deeplabv3plus/deeplabv3plus_r101-d16-mg124_4xb2-40k_cityscapes-512x1024.py",
        "ckpts/deeplabv3plus_r101-d16-mg124_512x1024_40k_cityscapes_20200908_005644-cf9ce186.pth",
    ),
    "PSPNet / 78,22": (
        "_78_22",
        "configs/pspnet/pspnet_r50b-d8_4xb2-80k_cityscapes-512x1024.py",
        "ckpts/pspnet_r50b-d8_512x1024_80k_cityscapes_20201225_094315-6344287a.pth",
    ),
    "UPerNet / 77,1": (
        "_77_10",
        "configs/upernet/upernet_r50_4xb2-40k_cityscapes-512x1024.py",
        "ckpts/upernet_r50_512x1024_40k_cityscapes_20200605_094827-aa54cb54.pth",
    ),
    "DeepLabV3+ / 76,26": (
        "_76_26",
        "configs/deeplabv3plus/deeplabv3plus_r18-d8_4xb2-80k_cityscapes-769x769.py",
        "ckpts/deeplabv3plus_r18-d8_769x769_80k_cityscapes_20201226_083346-f326e06a.pth",
    ),
    "FCN / 75,13": (
        "_75_13",
        "configs/fcn/fcn_r101-d8_4xb2-80k_cityscapes-512x1024.py",
        "ckpts/fcn_r101-d8_512x1024_80k_cityscapes_20200606_113038-3fb937eb.pth",
    ),
    "PSPNet / 74,09": (
        "_74_09",
        "configs/pspnet/pspnet_r50-d32_rsb_4xb2-adamw-80k_cityscapes-512x1024.py",
        "ckpts/pspnet_r50-d32_rsb-pretrain_512x1024_adamw_80k_cityscapes_20220316_141229-dd9c9610.pth",
    ),
    "FCN / 73,61": (
        "_73_61",
        "configs/fcn/fcn_r50-d8_4xb2-80k_cityscapes-512x1024.py",
        "ckpts/fcn_r50-d8_512x1024_80k_cityscapes_20200606_113019-03aa804d.pth",
    ),
    "FCN / 72,25": (
        "_72_25",
        "configs/fcn/fcn_r50-d8_4xb2-40k_cityscapes-512x1024.py",
        "ckpts/fcn_r50-d8_512x1024_40k_cityscapes_20200604_192608-efe53f0d.pth",
    ),
    "FCN / 71,11": (
        "_71_11",
        "configs/fcn/fcn_r18-d8_4xb2-80k_cityscapes-512x1024.py",
        "ckpts/fcn_r18-d8_512x1024_80k_cityscapes_20201225_021327-6c50f8b4.pth",
    ),
    "MobileNetV2 - PSPNet / 70,23": (
        "_70_23",
        "configs/mobilenet_v2/mobilenet-v2-d8_pspnet_4xb2-80k_cityscapes-512x1024.py",
        "ckpts/pspnet_m-v2-d8_512x1024_80k_cityscapes_20200825_124817-19e81d51.pth",
    ),
    "LRASPP - MobileNetV3 / 69,54": (
        "_69_54",
        "configs/mobilenet_v3/mobilenet-v3-d8_lraspp_4xb4-320k_cityscapes-512x1024.py",
        "ckpts/lraspp_m-v3-d8_512x1024_320k_cityscapes_20201224_220337-cfe8fb07.pth",
    ),
    "CGNet / 68,27": (
        "_68_27",
        "configs/cgnet/cgnet_fcn_4xb8-60k_cityscapes-512x1024.py",
        "ckpts/cgnet_512x1024_60k_cityscapes_20201101_110254-124ea03b.pth",
    ),
    "LRASPP - MobileNetV3 / 67,87": (
        "_67_87",
        "configs/mobilenet_v3/mobilenet-v3-d8-scratch_lraspp_4xb4-320k_cityscapes-512x1024.py",
        "ckpts/lraspp_m-v3-d8_scratch_512x1024_320k_cityscapes_20201224_220337-9f29cd72.pth",
    ),
}


def generate_random_string(length: int = 16) -> str:
    characters = string.ascii_letters + string.digits
    return "".join(random.choice(characters) for _ in range(length))


def extract_latest_session(session_list: list[str]) -> str | None:
    if not session_list:
        return None
    return session_list[-1]


def submit(session, slider1, slider2, slider3, slider4, slider5, slider6, textinput) -> None:
    sessionname = extract_latest_session(session)
    if not sessionname:
        gr.Warning("Please segment a video before submitting the survey.")
        return

    csv_filename = f"{sessionname}.csv"
    parts = sessionname.split("_", 1)
    session_name = parts[0]
    miou = parts[1].replace("_", ".") if len(parts) > 1 else ""

    data = [session_name, miou, slider1, slider2, slider3, slider4, slider5, slider6, textinput]
    with open(csv_filename, mode="w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "SessionName",
                "mIoU",
                "Slider1",
                "Slider2",
                "Slider3",
                "Slider4",
                "Slider5",
                "Slider6",
                "Textinput",
            ]
        )
        csv_writer.writerow(data)

    gr.Info("Thank you for your submission!")


def build_demo() -> gr.Blocks:
    demo = gr.Blocks(title="FACT-AV")
    with demo:
        session_var = gr.State([])
        gr.Markdown(
            """
            # FACT-AV
            Framework for Analyzing Visualization Sensitivity and Trust in Automated Vehicles.
            Models with mIoU from 82.58 to 86.20 run on the companion InternImage interface (`http://127.0.0.1:7861/`).
            """
        )
        video = gr.Video()
        dropdown_network = gr.Dropdown(
            list(MMSEG_NETWORKS.keys()),
            value="OCRNet / 81,35",
            label="Network",
            info="Choose your Network / mIoU performance on Cityscapes!",
        )
        b1 = gr.Button("Segment")

        survey_markdown = gr.Markdown(
            """
            # Survey
            Please answer only after generating and watching the segmented video.
            """,
            visible=False,
        )
        slider1 = gr.Slider(
            label="How much mental demand was involved in receiving and processing information?",
            value=10,
            minimum=1,
            maximum=20,
            step=1,
            visible=False,
        )
        slider2 = gr.Slider(
            label="I felt safe during the ride.",
            value=2,
            minimum=1,
            maximum=7,
            step=1,
            visible=False,
        )
        slider3 = gr.Slider(
            label="I trust the highly automated vehicle.",
            value=2,
            minimum=1,
            maximum=5,
            step=1,
            visible=False,
        )
        slider4 = gr.Slider(
            label="I was able to understand why things happened.",
            value=2,
            minimum=1,
            maximum=5,
            step=1,
            visible=False,
        )
        slider5 = gr.Slider(
            label="How would you rate the driving style of the automated vehicle? (1 = completely safe, 7 = completely dangerous)",
            value=3,
            minimum=1,
            maximum=7,
            step=1,
            visible=False,
        )
        slider6 = gr.Slider(
            label="I think the visualizations provided were reasonable.",
            value=2,
            minimum=1,
            maximum=7,
            step=1,
            visible=False,
        )
        textinput = gr.Textbox(
            label="Feedback", placeholder="Please feel free to enter feedback here.", visible=False
        )
        b2 = gr.Button("Submit Survey", visible=False)

        def inference(video_path, session, network):
            if init_model is None:
                raise RuntimeError(
                    "MMSegmentation is not installed in the active Python environment."
                )
            if not video_path:
                raise gr.Error("Please upload an input video first.")

            miou_suffix, rel_cfg, rel_ckpt = MMSEG_NETWORKS[network]
            input_config = str(Path("..") / rel_cfg)
            input_checkpoint = str(Path("..") / rel_ckpt)
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

            sessionname = generate_random_string() + miou_suffix
            session = list(session) + [sessionname]
            output_file = osp.join(osp.dirname(osp.abspath(__file__)), f"{sessionname}.mp4")

            model = init_model(input_config, input_checkpoint, device=device)
            if device.startswith("cpu"):
                model = revert_sync_batchnorm(model)

            cap = cv2.VideoCapture(video_path)
            assert cap.isOpened(), f"Failed to open input video: {video_path}"
            output_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            output_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            output_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                output_file, fourcc, output_fps, (output_width, output_height), True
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

                    result = inference_model(model, frame)
                    draw_img = show_result_pyplot(model, frame, result, opacity=0.5, show=False)
                    if draw_img.shape[0] != output_height or draw_img.shape[1] != output_width:
                        draw_img = cv2.resize(draw_img, (output_width, output_height))
                    writer.write(draw_img)
            finally:
                writer.release()
                cap.release()

            updates = [gr.update(visible=True) for _ in range(9)]
            return [session, output_file, *updates]

        b1.click(
            inference,
            inputs=[video, session_var, dropdown_network],
            outputs=[
                session_var,
                video,
                slider1,
                slider2,
                slider3,
                slider4,
                slider5,
                slider6,
                survey_markdown,
                textinput,
                b2,
            ],
        )
        b2.click(
            submit,
            inputs=[session_var, slider1, slider2, slider3, slider4, slider5, slider6, textinput],
        )
    return demo


if __name__ == "__main__":
    app = build_demo()
    app.queue()
    app.launch(server_port=7860)
