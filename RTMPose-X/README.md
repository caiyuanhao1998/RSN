# RSN + RTMPose-X

A top-down multi-person pose model with a high-resolution residual-step refiner, pooled spatial attention and proposal-conditioned confidence. It predicts 17 COCO joints from 384 × 288 person crops.

[Model and checkpoint](https://huggingface.co/CaiYuanhao/RSN) · [Online demo](https://huggingface.co/spaces/CaiYuanhao/RSN) · [Project page](https://caiyuanhao1998.github.io/RSN-Project/) · [RSN paper](https://arxiv.org/abs/2003.04030)

## COCO val2017

| Model | AP | AP50 | AP75 | AR |
| --- | ---: | ---: | ---: | ---: |
| RTMPose-X (reproduced) | 78.818 | 91.475 | 85.176 | 83.264 |
| RSN + RTMPose-X | **79.124** | **91.586** | **85.652** | **83.492** |
| Gain (points) | +0.306 | +0.111 | +0.476 | +0.228 |

Both models use the full COCO val2017 split with H56 person detections, flip inference, and OKS NMS. [Baseline metrics](results/baseline_official.json) · [Release metrics](results/release.json)

## Inference

Install the [shared CUDA environment](../README.md#1-create-environment) and run these commands from the repository root.

```bash
python RTMPose-X/pipeline.py input.jpg poses.jpg --device cuda
python RTMPose-X/pipeline.py input.mp4 poses.mp4 --device cuda
python app.py
```

The CLI and Gradio demo reuse `checkpoints/rsn-rtmpose-x.pth` and the cached YOLOX-S detector. Missing weights download automatically on first use. The pipeline batches person crops for CUDA pose inference. Add `--show-boxes` or `--flip` as needed. The video CLI streams frames to a downloadable H.264 MP4. The pose overlay is computed independently for each frame. [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)

The Image and Video tabs share two confidence sliders and the Show boxes and Flip inference options. Choose an example below the input or upload a file, then select **Estimate poses**. The local demo uses a 960 px maximum video side and does not collect usage counts.

The Python interface takes OpenCV BGR frames and returns the bounding box, detection confidence, and scored COCO joints for each person.

```python
import cv2
from pipeline import PosePipeline, draw_poses

pipeline = PosePipeline(device="cuda")
frame = cv2.imread("input.jpg")
poses = pipeline.predict(frame)
cv2.imwrite("poses.jpg", draw_poses(frame, poses))
```

Run the Python snippet from `RTMPose-X` or add that directory to `PYTHONPATH`.

## Training

Follow [Training in the main README](../README.md#4-training) for COCO and MPII.

## Evaluation

Run from the repository root with the prepared data cache and the published checkpoint.

```bash
RSN_RTMPOSE_DATA=RTMPose-X/data torchrun --standalone --nproc-per-node=8 \
  RTMPose-X/evaluate.py --checkpoint /path/to/rsn-rtmpose-x.pth \
  --output model_logs/rtmpose-x-validation --batch-size 32 --workers 4 --amp fp16
```

## Media

[Sports videos, GIFs and footage credits](MEDIA.md)
