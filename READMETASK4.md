# Real-Time Object Detector and Frame-by-Frame Contour Segmenter (YOLOv8 + OpenCV)

A computer-vision pipeline that extracts shapes from video with Gaussian filtering and adaptive thresholding, detects and tracks objects with a pre-trained YOLOv8 model, overlays live per-class counts on every frame, and logs frame-by-frame inference metrics. Built for the Progree AI internship (Task 4).

The full analysis is in the whitepaper: `whitepaper.pdf`.

## Pipeline
| Stage | Operation | Settings |
|---|---|---|
| 1 | Read frame (`cv2.VideoCapture`) | Native 3840×2160 |
| 2 | Grayscale + Gaussian blur | 5×5 kernel |
| 3 | Adaptive threshold | `ADAPTIVE_THRESH_GAUSSIAN_C`, block size 11, C = 2 |
| 4 | Morphological closing | 3×3 kernel |
| 5 | Contours, filtered by pixel-area bounds | 400 to 50,000 px² (scaled with the image) |
| 6 | Shape label | Polygon approximation + circularity: triangle / rectangle / circle / polygon |
| 7 | YOLOv8 detection + tracking (`model.track`) | Confidence 0.35, COCO classes, persistent IDs |
| 8 | Overlay | Contours, boxes with track IDs, FPS, shape count, per-class counts, threshold-mask inset |

The classical stage can run on a downscaled copy of the frame (`cv_scale`), with area bounds scaled accordingly and contours mapped back to full resolution.

## Experiment setup
- **Video:** traffic scene, 3840×2160, 50 fps, 2,208 frames; first 300 frames processed per configuration.
- **Hardware:** Kaggle notebook, NVIDIA Tesla T4 GPU.
- **Models:** YOLOv8n and YOLOv8s (COCO pre-trained, no training).
- **Statistics** exclude the first 5 frames (GPU warm-up). Total time covers the classical stage, YOLO detection and tracking, and counting; it excludes overlay drawing and video encoding.

## Results
| Configuration | Total (ms) | P95 (ms) | YOLO inference (ms) | Classical (ms) | FPS | Detections / frame | Mean conf. |
|---|---|---|---|---|---|---|---|
| A: YOLOv8n + classical (full-res) | 138.54 | 151.14 | 9.00 | 118.99 | 7.2 | 8.14 | 0.75 |
| B: YOLOv8n only | 18.82 | 22.33 | 9.44 | 0.00 | 53.1 | 8.14 | 0.75 |
| C: YOLOv8s + classical (full-res) | 145.71 | 156.38 | 19.27 | 115.94 | 6.9 | 11.23 | 0.72 |
| D: YOLOv8n + classical (0.25×) | 41.05 | 47.02 | 9.03 | 24.03 | 24.4 | 8.14 | 0.75 |

Distinct track IDs over the 300 frames: YOLOv8n found 9 cars, 5 persons, 1 bus; YOLOv8s found 12 cars, 8 persons, 1 bus. These are IDs issued by the tracker, not a verified count of real objects.

## Key findings
- **The classical stage was the bottleneck on 4K input:** about 119 ms of 138.5 ms per frame (~86%), while YOLOv8n inference took only 9 ms, because YOLO resizes the frame internally and the classical stage touches all 8.3 million pixels.
- **Downscaling it to 0.25× made it ~5× faster** (119 → 24 ms) and the whole pipeline ~3.4× faster (7.2 → 24.4 FPS) with identical detections.
- **YOLOv8s vs YOLOv8n:** ~2.1× slower inference (19.3 vs 9.0 ms), 38% more detections per frame, slightly lower mean confidence (0.72 vs 0.75).
- Only the YOLO-only configuration (53.1 FPS) keeps up with the 50 fps source.

## Limitations
- No ground-truth annotations, so speed and confidence are reported but not accuracy (precision, recall, mAP).
- Tracker ID counts may be inflated by ID switches.
- The effect of downscaling on the extracted contours was not quantified.
- One short clip on one GPU; classical-stage parameters were not tuned.

## Files
| File | Description |
|---|---|
| `task4_progree.ipynb` | Full notebook with outputs |
| `summary_metrics.csv` | Table of results above |
| `frame_metrics.csv` | Per-frame metrics for all four configurations |
| `fig1_fps.png` to `fig4_counts.png` | Throughput, latency distribution, latency breakdown, class counts |
| `sample_frame_30.png`, `sample_frame_150.png` | Output frames |
| `demo_small.mp4` | 10-second demo of the output video |
| `whitepaper.pdf` | Model performance whitepaper |

## Run it
1. Open the notebook on Kaggle (or Colab) with a GPU and internet enabled.
2. Add your own video as a dataset input; the notebook finds the first `.mp4` or `.mov` under `/kaggle/input`.
3. Run all cells. YOLO weights download automatically.

Parameters worth changing: `MAX_FRAMES`, `CLASSES` (for example `[0, 2, 3, 5, 7]` for people and vehicles only), and the `cv_scale` of each experiment.
