"""Gradio interface for RSN image and video inference."""
from base64 import b64encode
from functools import lru_cache, partial
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ZERO_GPU = os.environ.get("SPACES_ZERO_GPU", "").lower() in {"1", "true", "t"}
if ZERO_GPU:
    import spaces

import cv2
import gradio as gr
from gradio.utils import get_upload_folder
import torch

from pipeline import (MODEL_REPO, PosePipeline, draw_poses, load_pose_model,
                      process_video, resolve_detector_weights)

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"
BADGES = ROOT.parent / "figures" / "badges"
TITLE = "RSN · ECCV 2020"
CODE = "https://github.com/caiyuanhao1998/RSN"
WEIGHTS = f"https://huggingface.co/{MODEL_REPO}"
SITE = "https://caiyuanhao1998.github.io/RSN-Project/"
PAPER = "https://arxiv.org/abs/2003.04030"
RESOURCES = (
    ("GitHub", "github", CODE),
    ("知乎 · 中文解读", "zhihu", "https://zhuanlan.zhihu.com/p/112297707"),
    ("arXiv paper", "arxiv", PAPER),
    ("Project page", "project", SITE),
    ("COCO 2019 Keypoints winner", "coco-winner", SITE + "coco-leaderboard-2019.html"),
    ("COCO 2019 Best Paper", "coco-best-paper", CODE + "/blob/master/figures/2019_best_paper.png"),
    ("Hugging Face models", "huggingface-models", WEIGHTS),
)


DETECTOR_WEIGHTS = None
PRELOADED_POSE_MODEL = None
if ZERO_GPU:
    # ZeroGPU transfers weights placed on CUDA during startup to its workers.
    torch.set_num_threads(1)
    PRELOADED_POSE_MODEL = load_pose_model(None, "cuda")
    DETECTOR_WEIGHTS = resolve_detector_weights()


@lru_cache(maxsize=1)
def get_pipeline():
    device = "cuda" if ZERO_GPU else os.environ.get("RSN_DEVICE")
    cuda = torch.cuda.is_available() if not device else device.startswith("cuda")
    return PosePipeline(
        detector_weights=DETECTOR_WEIGHTS,
        device=device,
        threads=int(os.environ.get("RSN_THREADS", "2")),
        pose_batch=16 if cuda else 4,
        pose_model=PRELOADED_POSE_MODEL,
    )


def check_confidence(person_score, joint_score):
    if any(value is None or not .05 <= value <= .95 for value in (person_score, joint_score)):
        raise gr.Error("Enter both confidence values between 0.05 and 0.95.")


def estimate_image(image, person_score, joint_score, show_boxes, flip):
    if image is None:
        raise gr.Error("Upload an image or select an example.")
    check_confidence(person_score, joint_score)
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    poses = get_pipeline().predict(frame, person_score, flip)
    result = cv2.cvtColor(draw_poses(frame, poses, joint_score, show_boxes), cv2.COLOR_BGR2RGB)
    count = len(poses)
    message = "1 person detected." if count == 1 else f"{count} people detected."
    return result, message


def estimate_video(video, person_score, joint_score, show_boxes, flip, max_side, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video or select an example.")
    check_confidence(person_score, joint_score)
    progress(0, desc="Loading pose estimator")
    pipeline = get_pipeline()
    cache = Path(get_upload_folder())
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, suffix=".mp4", prefix="rsn-pose-", delete=False) as handle:
        output = Path(handle.name)

    def report(fraction):
        progress(fraction, desc="Estimating poses")

    try:
        stats = process_video(pipeline, video, output, person_score, joint_score,
                              show_boxes, flip, int(max_side), progress=report)
    except (ValueError, OSError, RuntimeError) as exc:
        output.unlink(missing_ok=True)
        raise gr.Error(str(exc)) from exc
    people = "1 person" if stats["max_people"] == 1 else f"{stats['max_people']} people"
    frames = "1 frame" if stats["frames"] == 1 else f"{stats['frames']} frames"
    return str(output), f"{frames} · Up to {people}"


def video_gpu_duration(video, *_args, **_kwargs):
    if not video:
        return 8
    capture = cv2.VideoCapture(str(video))
    try:
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        capture.release()
    # The timed demo clips used at most 0.4 seconds per frame on the GPU path.
    return math.ceil(8 + 0.55 * frames) if math.isfinite(frames) and frames > 0 else 60


if ZERO_GPU:
    estimate_image = spaces.GPU(duration=8)(estimate_image)
    estimate_video = spaces.GPU(duration=video_gpu_duration)(estimate_video)


def media_examples(sources):
    examples = []
    with gr.Row(elem_classes="pose-samples"):
        gr.HTML("<h2>Examples</h2>", apply_default_css=False, elem_classes="pose-samples-label")
        for path in sources:
            thumbnail = path.with_suffix(".jpg")
            button = gr.Button(
                path.stem.title(), icon=thumbnail if thumbnail.is_file() else None,
                size="sm", scale=0, min_width=0, elem_classes="pose-example",
            )
            examples.append((button, path))
    return examples


def result_heading():
    with gr.Row(elem_classes="pose-result-heading"):
        gr.HTML("<h2>Estimated poses</h2>", apply_default_css=False)
        return gr.Markdown(elem_classes="pose-status", min_width=0)


def media_controls(kind, status):
    with gr.Row(elem_id=f"{kind}-controls", elem_classes="pose-actions"):
        upload = gr.UploadButton(
            f"Upload {kind}", file_types=[kind], size="md", min_width=0, elem_classes="pose-upload",
        )
        run = gr.Button("Estimate poses", variant="primary", size="md", min_width=0)
    return upload, run, status


def set_source(path):
    return str(path), None, ""


def clear_result():
    return None, ""


def connect_media(fn, source, settings, result, controls, examples):
    upload, run, status = controls
    inputs = [source, *settings]
    outputs = [result, status]
    immediate = dict(queue=False, show_progress="hidden", api_visibility="private")
    upload.upload(set_source, upload, [source, *outputs], **immediate)
    gr.on([source.input, source.clear], clear_result, outputs=outputs, **immediate)
    run.click(fn, inputs, outputs, api_name=fn.__name__, concurrency_id="pose")
    for button, path in examples:
        button.click(partial(set_source, path), outputs=[source, *outputs], **immediate)


def project_badges():
    links = []
    for label, name, url in RESOURCES:
        svg = (BADGES / f"{name}.svg").read_bytes()
        data = b64encode(svg).decode("ascii")
        links.append(
            f'<a href="{url}" title="{label}" target="_blank" rel="noopener noreferrer">'
            f'<img src="data:image/svg+xml;base64,{data}" alt="{label}"></a>'
        )
    return '<nav aria-label="Project resources">' + "".join(links) + '</nav>'


def build_demo():
    # Keep bundled media available when temporary inference results expire.
    gr.set_static_paths(paths=[EXAMPLES])
    panel = dict(show_label=False, min_width=0, height="var(--pose-media-height)",
                 elem_classes="pose-media")
    with gr.Blocks(title=TITLE, fill_width=True, delete_cache=(3600, 86400)) as demo:
        with gr.Row(elem_id="pose-header"):
            gr.HTML(f"<h1>{TITLE}</h1><p>Multi-person pose estimation</p>",
                    apply_default_css=False, elem_id="pose-heading")
            gr.HTML(project_badges(), apply_default_css=False, elem_id="pose-badges")
        with gr.Column(min_width=0, elem_id="pose-workspace"):
            with gr.Tabs(elem_id="pose-tabs"):
                with gr.Tab("Image", elem_id="image-tab"):
                    with gr.Column(min_width=0, elem_classes=["pose-pane", "pose-input"]):
                        gr.HTML("<h2>Original image</h2>", apply_default_css=False)
                        input_image = gr.Image(
                            value=str(EXAMPLES / "basketball.jpg"), label="Original image",
                            type="numpy", image_mode="RGB", interactive=True,
                            sources=["upload", "clipboard", "webcam"], buttons=["fullscreen"],
                            elem_id="image-source", **panel,
                        )
                    image_examples = media_examples(sorted(EXAMPLES.glob("*.jpg")))
                    with gr.Column(min_width=0, elem_classes=["pose-pane", "pose-output"]):
                        image_status = result_heading()
                        output_image = gr.Image(
                            label="Estimated poses",
                            interactive=False, buttons=["fullscreen", "download"],
                            elem_id="image-result", **panel,
                        )
                with gr.Tab("Video", elem_id="video-tab"):
                    video_sources = sorted((EXAMPLES / "videos").glob("*.mp4"))
                    with gr.Column(min_width=0, elem_classes=["pose-pane", "pose-input"]):
                        gr.HTML("<h2>Original video</h2>", apply_default_css=False)
                        input_video = gr.Video(
                            value=video_sources[0] if video_sources else None,
                            label="Original video",
                            sources=["upload", "webcam"], interactive=True,
                            elem_id="video-source", **panel,
                        )
                        # Keep the existing API's max_side choices. The demo always uses 960 px.
                        resolution = gr.Dropdown([640, 960, 1280], value=960, visible=False)
                    video_examples = media_examples(video_sources)
                    with gr.Column(min_width=0, elem_classes=["pose-pane", "pose-output"]):
                        video_status = result_heading()
                        output_video = gr.Video(
                            label="Estimated poses",
                            format="mp4", interactive=False, buttons=["download"],
                            elem_id="video-result", **panel,
                        )
            with gr.Row(elem_id="pose-settings"):
                gr.HTML("<h2>Settings</h2>", apply_default_css=False, elem_id="settings-heading")
                confidence = dict(value=.30, minimum=.05, maximum=.95, step=.01, precision=2,
                                  min_width=0, buttons=[], elem_classes="pose-confidence")
                person = gr.Slider(label="Person confidence", elem_id="person-score", **confidence)
                boxes = gr.Checkbox(label="Show boxes", min_width=0, elem_id="show-boxes")
                joint = gr.Slider(label="Joint confidence", elem_id="joint-score", **confidence)
                flip = gr.Checkbox(label="Flip inference", min_width=0, elem_id="use-flip")
        image_controls = media_controls("image", image_status)
        video_controls = media_controls("video", video_status)
        options = [person, joint, boxes, flip]
        connect_media(estimate_image, input_image, options, output_image, image_controls, image_examples)
        connect_media(estimate_video, input_video, [*options, resolution], output_video, video_controls, video_examples)
    return demo.queue(default_concurrency_limit=1)


demo = build_demo()

if __name__ == "__main__":
    fonts = tuple(gr.themes.Font(name) for name in ("Inter", "system-ui", "sans-serif"))
    theme = gr.themes.Base(primary_hue="indigo", neutral_hue="slate", font=fonts).set(
        body_background_fill="#f5f7fb", border_color_primary="#d6deea",
        body_text_color_subdued="#475870", body_text_color_subdued_dark="*neutral_300",
        button_primary_background_fill="#3659a1", button_primary_background_fill_hover="#294783",
        button_primary_background_fill_dark="#425fa6", button_primary_background_fill_hover_dark="#506eb8",
        button_primary_text_color="white", button_primary_text_color_dark="white",
        layout_gap="12px", block_shadow="none",
    )
    demo.launch(
        theme=theme,
        css_paths=ROOT / "app.css",
        js="""() => {
            // The Hub resizes its iframe to the app. Use the outer viewport to size previews.
            const root = document.documentElement;
            function fit(height) {
                if (height <= 0) return;
                const tabs = document.getElementById("pose-tabs");
                tabs?.classList.toggle("pose-short", height < 710);
                tabs?.classList.toggle("pose-compact", height < 678);
                if (root.style.getPropertyValue("--pose-viewport") === height + "px") return;
                root.style.setProperty("--pose-viewport", height + "px");
                if (window.parentIFrame?.size) {
                    requestAnimationFrame(() => {
                        const app = document.getElementById("pose-header")?.parentElement;
                        if (app) window.parentIFrame.size(Math.ceil(app.offsetTop + app.offsetHeight + 14));
                    });
                }
            }
            if (window.parent === window) {
                window.addEventListener("resize", () => fit(innerHeight));
                fit(innerHeight);
                return;
            }
            function connect() {
                if (!window.parentIFrame?.getPageInfo) return;
                window.removeEventListener("message", connect);
                window.parentIFrame.getPageInfo(({clientHeight, offsetTop}) => {
                    fit(clientHeight - Math.max(0, offsetTop));
                });
            }
            window.addEventListener("message", connect);
            connect();
        }""",
        footer_links=[],
    )
