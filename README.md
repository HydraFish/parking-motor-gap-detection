# Motorcycle Parking Gap Detection

A computer vision prototype for motorcycle parking areas without individually marked bays. A YOLOv8n checkpoint detects motorcycles in video; a separate geometric algorithm estimates whether the visible space along a configured parking row could accommodate additional motorcycles. A Streamlit dashboard provides a simple upload and video preview workflow.

**This is a proof of concept.** Gap capacity is an estimate based on image coordinates and a camera-specific reference pitch, not a measured physical distance or a validated number of available spaces.

![Parking row and motorcycle detection preview](outputs/preview_video2.jpg)

## How it works

1. **Detect motorcycles.** `best.pt` produces motorcycle bounding boxes. The bottom center of each box approximates the motorcycle's position on the ground.
2. **Assign parking rows.** A camera profile in `video_configs.json` defines polygons for the parking rows. Detections are included only when their bottom center falls within a row polygon and its configured boundary interval. Roadways outside the rows are excluded.
3. **Estimate gaps.** Motorcycles in a row are ordered along its axis. The distance between adjacent positions is compared with that row's `reference_pitch`. Gap is **calculated from detections**; it is not a YOLO class.
4. **Handle row edges cautiously.** Edge gaps are considered only when the configured physical end of the row is visible. An empty row is reported only when both physical ends are visible. The current camera profiles mark cropped or continuing row ends as not visible.
5. **Stabilize the display.** Optional temporal smoothing requires a gap to persist before it appears and tolerates brief detection losses. This does not track individual motorcycles or retrain the detector.

For adjacent motorcycles, the initial internal-gap estimate is:

```text
capacity = max(0, floor(distance / reference_pitch + tolerance) - 1)
```

All distances here are in image pixels after scaling the configured pitch to the frame. The result is an approximate number of additional motorcycles, not a guarantee that a motorcycle can safely park there.

## Quick start

Use a Python environment compatible with the packages in `requirements.txt` (Python 3.10 or 3.11 is a practical starting point).

```bash
git clone https://github.com/HydraFish/parking-motor-gap-detection.git
cd parking-motor-gap-detection
python -m pip install -r requirements.txt
```

The repository includes `best.pt` and example camera profiles, but the original input videos are not included.

### Streamlit dashboard

```bash
python -m streamlit run streamlit_app.py
```

Upload a video to run inference, view progress, inspect the annotated output, and download the result. On Windows, `run_dashboard.bat` is also provided. In automatic mode, a known filename can select its calibrated profile. An unfamiliar video falls back to `generic_detection`, which draws detections without estimating parking gaps.

### Process one video from the command line

```bash
python process_parking_video.py --model best.pt --input path/to/video.mp4 --output outputs/result.mp4 --config video_configs.json --profile auto
```

Use `--profile generic_detection` to explicitly request bounding boxes only. Use a named gap profile only for footage from the matching camera view. The CLI defaults to CPU; `--device 0` selects the first CUDA GPU when available.

### Run the configured campus examples

`run_demo.py` looks for seven specifically named campus videos under `data/`, skips those that are absent, and writes processed videos to `outputs/same_camera_gap_test/`:

```bash
python run_demo.py
```

See the `VIDEOS` list in [run_demo.py](run_demo.py) for the exact input filenames. Put your own footage through the single-video command or the dashboard instead of renaming it to a campus example just to select a profile.

## Camera calibration

Parking rows are continuous regions, not a grid of one space per motorcycle. Each camera angle therefore needs its own profile in [video_configs.json](video_configs.json):

| Setting | Purpose |
| --- | --- |
| `mode` | `detection_only` or `gap` |
| `rows[].polygon` | Visible parking area for one row; exclude the road |
| `rows[].axis` | Direction along which neighboring motorcycles are ordered |
| `boundary_start`, `boundary_end` | Interval used for row membership and possible edge gaps |
| `boundary_visibility` | Whether each endpoint is a visible physical end of the row |
| `reference_pitch` | Approximate normal motorcycle spacing for that row |
| `temporal_smoothing` | Persistence and release times for displayed gaps |
| `conf`, `imgsz`, `inference_stride` | Detector threshold, image size, and inference interval |

Polygon and boundary points use normalized coordinates from 0 to 1. For example, `[0.5, 0.25]` is halfway across the frame and one quarter down. A different camera position or zoom requires checking the polygons, boundaries, and pitch again. The system does not automatically recognize which part of an arbitrary video is a valid parking row.

The `video2_gap_demo` profile uses a 1.5-second activation period and a 0.75-second release period. Its row ends are marked as not physically visible, so internal gaps can be shown while edge and empty-row capacities are withheld.

## What the annotations mean

- **Blue boxes:** motorcycle detections from YOLO.
- **Yellow points:** bottom-center positions used by the geometry.
- **Cyan outlines:** configured parking-row regions.
- **Green:** estimated gap between adjacent motorcycles (`internal`).
- **Orange:** gap from a visible physical row edge to a motorcycle (`edge_start` or `edge_end`).
- **Purple:** an empty row with both physical ends visible (`empty_row`).

Colors indicate the type of estimate, not a ground-truth parking-space label. Depending on the profile, the output also displays detection, gap, and additional-capacity counts.

## Project files

| File | Role |
| --- | --- |
| [`best.pt`](best.pt) | YOLOv8n motorcycle detector checkpoint |
| [`process_parking_video.py`](process_parking_video.py) | Video inference, row geometry, gap estimation, and rendering |
| [`video_configs.json`](video_configs.json) | Per-camera detection and gap profiles |
| [`streamlit_app.py`](streamlit_app.py) | Video upload and results dashboard |
| [`run_demo.py`](run_demo.py) | Batch runner for named campus example videos |
| [`run_campus_baseline.py`](run_campus_baseline.py) | Campus baseline analysis script |
| [`test_gap_calculation.py`](test_gap_calculation.py) | Geometry and boundary tests |
| [`test_temporal_smoothing.py`](test_temporal_smoothing.py) | Temporal smoothing tests |
| [`DASHBOARD_GUIDE.md`](DASHBOARD_GUIDE.md) | Additional dashboard and presentation notes |

Run the algorithm tests with:

```bash
python -m unittest -v test_gap_calculation test_temporal_smoothing
```

## Limitations

The detector may miss distant, crowded, or occluded motorcycles and may place one box around several motorcycles. Any such error affects the gap estimate. Perspective, camera movement, parking angle, and non-motorcycle obstacles also matter. The camera profiles are manually calibrated, and this repository does not provide an independently labeled ground truth for gap capacity or a measured distance in meters. Treat displayed capacity as a qualitative estimate for the configured view.

This repository is a group computer vision prototype. The included checkpoint, source code, and previews are for studying the workflow; the input videos and training dataset are not bundled here.
