import csv
import os.path as osp
import random
import string

import cv2
import gradio as gr
import torch

try:
    import mmcv_custom  # noqa: F401
    import mmseg_custom  # noqa: F401
    from mmcv.runner import load_checkpoint
    from mmseg.apis import inference_segmentor, init_segmentor
    from mmseg.core import get_classes
    from mmseg.core.evaluation import get_palette
except ImportError:
    init_segmentor = None


INTERNIMAGE_NETWORKS = {
    "UperNet + InternImage - InternImage-XL / 86,2": (
        "_86_20",
        "configs/cityscapes/upernet_internimage_xl_512x1024_160k_mapillary2cityscapes.py",
        "ckpts/upernet_internimage_xl_512x1024_160k_mapillary2cityscapes.pth",
    ),
    "SegFormerHead + InternImage - InternImage-L / 85,16": (
        "_85_16",
        "configs/cityscapes/segformer_internimage_l_512x1024_160k_mapillary2cityscapes.py",
        "ckpts/segformer_internimage_l_512x1024_160k_mapillary2cityscapes.pth",
    ),
    "UperNet + InternImage - InternImage-L / 83,68": (
        "_83_68",
        "configs/cityscapes/upernet_internimage_l_512x1024_160k_cityscapes.py",
        "ckpts/upernet_internimage_l_512x1024_160k_cityscapes.pth",
    ),
    "UperNet + InternImage - InternImage-T / 82,58": (
        "_82_58",
        "configs/cityscapes/upernet_internimage_t_512x1024_160k_cityscapes.py",
        "ckpts/upernet_internimage_t_512x1024_160k_cityscapes.pth",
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
            Models with mIoU from 67.87 to 81.35 run on the companion MMSegmentation interface (`http://127.0.0.1:7860/`).
            """
        )
        video = gr.Video()
        dropdown_network = gr.Dropdown(
            list(INTERNIMAGE_NETWORKS.keys()),
            value="UperNet + InternImage - InternImage-XL / 86,2",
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
            if init_segmentor is None:
                raise RuntimeError(
                    "InternImage / mmseg_custom is not installed in the active environment."
                )
            if not video_path:
                raise gr.Error("Please upload an input video first.")

            miou_suffix, input_config, input_checkpoint = INTERNIMAGE_NETWORKS[network]
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            palette = "cityscapes"

            sessionname = generate_random_string() + miou_suffix
            session = list(session) + [sessionname]
            output_file = osp.join(osp.dirname(osp.abspath(__file__)), f"{sessionname}.mp4")

            model = init_segmentor(input_config, checkpoint=None, device=device)
            checkpoint = load_checkpoint(model, input_checkpoint, map_location="cpu")
            if "CLASSES" in checkpoint.get("meta", {}):
                model.CLASSES = checkpoint["meta"]["CLASSES"]
            else:
                model.CLASSES = get_classes(palette)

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

                    result = inference_segmentor(model, frame)
                    draw_img = model.show_result(
                        frame, result, palette=get_palette(palette), show=False, opacity=0.5
                    )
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
    app.launch(server_port=7861)
