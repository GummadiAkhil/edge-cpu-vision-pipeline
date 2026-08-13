from gst_pipelines.video_feed import start_video_feed
from gst_pipelines.video_transmission import start_video_transmission
from yolo_ncnn import YOLO

import numpy as np
import yaml, time
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst
Gst.init(None)


# loading gst configuration
with open("./configs/gst_config.yaml") as gst_config:
    data = yaml.safe_load(gst_config)

    frame_width, frame_height = data["camera_resolution"]
    fps = data["camera_fps"]
    device_node = data["camera_device_node"]

    udp_port = data["udp_port"]
    ip_address = data["ip_address"]
    bitrate = data["bitrate"]

def read_frames(appsink):
    sample = appsink.emit("pull-sample")
    if sample is not None:
        GstBuffer = sample.get_buffer()

        success, map_info = GstBuffer.map(Gst.MapFlags.READ)

        if success:
            frame = np.ndarray(
                    (frame_height, frame_width, 3),
                    buffer=map_info.data,
                    dtype=np.uint8,
                )

            GstBuffer.unmap(map_info)
        else:
            # print("failed")
            return None
    else:
        # print("empty samples")
        return None

    return frame

def transmit_frame(appsrc, frame):
    frame_bytes = frame.tobytes()
    buffer = Gst.Buffer.new_allocate(None, len(frame_bytes), None)
    buffer.fill(0, frame_bytes)

    res = appsrc.emit("push-buffer", buffer)
    if res != Gst.FlowReturn.OK:
        print("frame pusing failed")


# starting video feed pipeline
appsink, feed_pipeline = start_video_feed(frame_width, frame_height, fps, device_node)

# starting video transmission pipeline
appsrc, transmission_pipeline = start_video_transmission(frame_width, frame_height, fps, bitrate, ip_address, udp_port)

try:
    # loading yolo_ncnn
    yolo_ncnn = YOLO()

    while True:
        # fetching video frames
        frame = read_frames(appsink)

        if frame is not None:
            # yolo ncnn inference
            frame = yolo_ncnn.inference(frame)

            transmit_frame(appsrc, frame)

except Exception as e:
    print(e)
finally:
    feed_pipeline.set_state(Gst.State.NULL)
    transmission_pipeline.set_state(Gst.State.NULL)
        
