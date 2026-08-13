# edge-cpu-vision-pipeline

A real-time computer vision pipeline implemented in Python that captures
video from a V4L2-compatible camera, performs YOLOv8n object detection using
NCNN, overlays detections using OpenCV, and transmits the processed video
over H.264/RTP/UDP using GStreamer.

The project is designed for CPU-based AI inference, low-latency video
processing, and network video transmission on edge hardware.

## Overview

The pipeline combines camera capture, AI inference, image processing,
video encoding, and network transmission into a single end-to-end workflow.

The camera provides an MJPEG video stream which is captured using GStreamer's
`v4l2src`. The MJPEG stream is decoded and converted into BGR frames before
being passed to the Python application through `appsink`.

Each frame is then processed by a YOLOv8n model exported to NCNN format.
The NCNN inference output is post-processed using confidence thresholding
and Non-Maximum Suppression (NMS). The resulting bounding boxes are drawn
onto the original frame using OpenCV.

The processed frame is then pushed back into a GStreamer pipeline through
`appsrc`, converted to NV12, encoded using `x264enc`, packetized as RTP,
and transmitted over UDP.


## Pipeline Architecture

```text
                     CAMERA
                        │
                        ▼
                 V4L2 / MJPEG
                        │
                        ▼
                    v4l2src
                        │
                        ▼
                    jpegdec
                        │
                        ▼
                 videoconvert
                        │
                        ▼
                     appsink
                        │
                        ▼
                  Python / NumPy
                        │
                        ▼
                 YOLOv8n + NCNN
                        │
                        ▼
              Preprocessing / Inference
                        │
                        ▼
             Postprocessing + NMS
                        │
                        ▼
                  OpenCV Overlay
                        │
                        ▼
                     appsrc
                        │
                        ▼
                 videoconvert
                        │
                        ▼
                    NV12
                        │
                        ▼
                    x264enc
                        │
                        ▼
                   h264parse
                        │
                        ▼
                  rtph264pay
                        │
                        ▼
                    udpsink
                        │
                        ▼
                 Network / UDP
                        │
                        ▼
                   Remote Host

```

## Features

- Real-time V4L2 camera capture using GStreamer
- MJPEG video input
- YOLOv8n object detection using NCNN
- CPU-based neural network inference
- OpenCV-based image processing and bounding-box visualization
- Letterbox preprocessing
- Confidence thresholding
- Non-Maximum Suppression (NMS)
- H.264 video encoding
- RTP packetization
- UDP video transmission
- Low-latency GStreamer pipeline
- Configurable camera, network, and inference parameters

## Test Platform

The pipeline was developed and tested on a Linux-based laptop using
CPU-based inference and video encoding.

The implementation does not require GPU acceleration and is designed
to be portable to CPU-based edge devices. However, deployment on other
edge platforms has not been tested yet.

## Software Requirements

- Linux
- Python 3
- GStreamer 1.x
- OpenCV
- NCNN
- NumPy
- PyYAML
- PyGObject

### GStreamer Plugins

The following GStreamer elements are required:

- `v4l2src`
- `jpegdec`
- `videoconvert`
- `appsink`
- `appsrc`
- `queue`
- `x264enc`
- `h264parse`
- `rtph264pay`
- `udpsink`

## Project Structure

```text
EDGE_vision_pipeline/
│
├── main.py
├── yolo_ncnn.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── configs/
│   ├── gst_config.yaml
│   └── yolo_config.yaml
│
├── gst_pipelines/
│   ├── video_feed.py
│   └── video_transmission.py
│
└── models/
    ├── model.ncnn.param
    └── model.ncnn.bin
```

## Installation

Clone the repository:

```bash
git clone https://github.com/GummadiAkhil/edge-cpu-vision-pipeline.git
cd edge-cpu-vision-pipeline

sudo apt update

sudo apt install \
    v4l-utils \
    python3-gi \
    python3-gst-1.0 \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav


pip3 install -r requirements.txt
```

## YOLOv8n + NCNN

The project uses a YOLOv8n model exported to NCNN format for CPU-based inference.

The model files are not included in this repository. Place your NCNN
model files in the `models/` directory before running the pipeline.

Expected files:

```text
models/
└── # Place YOLOv8n NCNN model files here
```

## Configuration

The pipeline configuration can be modified through the YAML configuration files.

Important parameters include:

- Camera device
- Camera resolution
- Camera FPS
- Destination IP address
- UDP port
- Video bitrate
- YOLO confidence threshold
- IoU threshold
- Model input resolution

## Camera Setup

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
```

## Running the Pipeline

After configuring the camera and destination IP address, run:

```bash
python3 main.py
```

## Receiving the Video

On the receiving machine, run:

```bash
gst-launch-1.0 \
    udpsrc port=5600 \
    ! "application/x-rtp,media=video,clock-rate=90000,encoding-name=H264,payload=96" \
    ! rtph264depay \
    ! h264parse \
    ! avdec_h264 \
    ! videoconvert \
    ! autovideosink sync=false
```

## Performance

The pipeline was tested on a Linux-based laptop using CPU-based NCNN inference.

### YOLOv8n Inference Performance

| NCNN Threads | Approx. FPS | CPU Usage |
|--------------|-------------|-----------|
| 4            | 30 FPS      | ~55%      |

> Performance results are specific to the test laptop and may vary
> significantly depending on the target hardware.

## Latency

Measured GStreamer pipeline latency:

| Pipeline | Measured Latency |
|----------|------------------|
| Video feed pipeline | ~12–13 ms |
| Video transmission pipeline | ~12–13 ms |

> Note: These values represent measured GStreamer pipeline latency and
> do not represent complete camera-to-display end-to-end latency.

## Technical Details

### Camera Capture

The camera stream is captured using `v4l2src` and decoded from MJPEG
using `jpegdec`.

Frames are converted to BGR and delivered to the Python application
through `appsink`.

### Inference

The YOLOv8n model is exported to NCNN format and executed using CPU-based
NCNN inference.

### Post-processing

The model output is processed using:

- Confidence thresholding
- Bounding-box coordinate conversion
- Non-Maximum Suppression
- Letterbox coordinate restoration

### Video Transmission

Processed frames are pushed into GStreamer through `appsrc`.

The frames are converted to NV12, encoded using `x264enc`, packetized
using `rtph264pay`, and transmitted through `udpsink`.


## Limitations

- Current inference is CPU-based.
- H.264 encoding is CPU-based using `x264enc`.
- Performance depends on NCNN thread configuration.
- UDP does not guarantee packet delivery.
- Network packet loss can affect the received video.
- Measured GStreamer latency does not represent complete camera-to-display
  latency.
- Current implementation processes frames sequentially.


## Future Improvements

- INT8 NCNN quantization
- Asynchronous frame capture and inference
- Separate capture, inference, and transmission threads
- Hardware-accelerated H.264 encoding
- Zero-copy buffer processing
- Improved end-to-end latency measurement
- Object tracking
- RTP receiver implementation
- Packet-loss handling
- Detailed CPU and memory profiling
- Further inference optimization

## Acknowledgements

This project uses the following open-source technologies:

- GStreamer
- OpenCV
- NCNN
- Ultralytics YOLOv8n

Please refer to the respective upstream projects for licensing and
attribution requirements.


## License

The licensing of this project and its model files should be considered
alongside the licenses of all third-party dependencies used by the project.

See the `LICENSE` file for the applicable project license.


## Author

**Gummadi Akhil**

Software Engineer

Areas of interest:

- Computer Vision
- Edge AI
- Real-Time Video Processing
- GStreamer
- Embedded Systems
- Neural Network Optimization
