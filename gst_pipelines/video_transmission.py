import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

"""
this pipeline lateny is 12-13ms
"""

def start_video_transmission(frame_width, frame_height, fps, bitrate, ip_address, udp_port):

    # Creating empty pipeline
    pipeline = Gst.Pipeline.new("video_transmission")

    # Creating elements
    appsrc = Gst.ElementFactory.make("appsrc", "appsrc")
    queue = Gst.ElementFactory.make("queue", "queue")
    videoconvert = Gst.ElementFactory.make("videoconvert", "videoconvert")
    capsfilter = Gst.ElementFactory.make("capsfilter", "capsfilter")
    h264enc = Gst.ElementFactory.make("x264enc", "x264enc")
    h264parse = Gst.ElementFactory.make("h264parse", "h264parse")
    rtph264pay = Gst.ElementFactory.make("rtph264pay", "rtph264pay")
    udpsink = Gst.ElementFactory.make("udpsink", "udpsink")
    
    # Configuring elements
    appsrc.set_property("do-timestamp", True)
    appsrc.set_property("is-live", True)
    appsrc.set_property("min-latency", 0)
    appsrc.set_property("format", Gst.Format.TIME)
    appsrc_caps = Gst.Caps.from_string(
        f"video/x-raw, format=BGR, width={frame_width}, height={frame_height}, framerate={fps}/1"
    )
    appsrc.set_property("caps", appsrc_caps)

    queue.set_property("leaky", 2)
    queue.set_property("max-size-buffers", 2)
    queue.set_property("max-size-bytes", frame_width*frame_height*3*2)
    queue.set_property("max-size-time", 0)

    video_cvt_caps = Gst.Caps.from_string(
        "video/x-raw, format=NV12"
    )
    capsfilter.set_property("caps", video_cvt_caps)

    h264enc.set_property("b-adapt", False)
    h264enc.set_property("bframes", 0)
    h264enc.set_property("bitrate", bitrate)
    h264enc.set_property("speed-preset", "ultrafast")
    h264enc.set_property("tune", "zerolatency")
    h264enc.set_property("key-int-max", fps)
    h264enc.set_property("ref", 1) 
    # h264enc.set_property("cabac", False)

    h264parse.set_property("config-interval", -1)
    rtph264pay.set_property("config-interval", -1)

    udpsink.set_property("host", ip_address)
    udpsink.set_property("port", udp_port)
    udpsink.set_property("sync", False)
    udpsink.set_property("buffer-size", 2097152)

    # Adding elements to pipeline
    pipeline.add(appsrc)
    pipeline.add(queue)
    pipeline.add(videoconvert)
    pipeline.add(capsfilter)
    pipeline.add(h264enc)
    pipeline.add(h264parse)
    pipeline.add(rtph264pay)
    pipeline.add(udpsink)
    
    # Linking elements
    appsrc.link(queue)
    queue.link(videoconvert)
    videoconvert.link(capsfilter)
    capsfilter.link(h264enc)
    h264enc.link(h264parse)
    h264parse.link(rtph264pay)
    rtph264pay.link(udpsink)

    pipeline.set_state(Gst.State.PLAYING)

    return appsrc, pipeline


if __name__ == "__main__":
    import cv2

    appsrc, pipeline = start_video_transmission(1280, 720, 30, 2000, "172.16.1.152", 5601)
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_TYPE, cv2.VideoWriter.fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    try:
        while cap.isOpened():
            res, frame = cap.read()
            if not res:
                break

            frame_bytes = frame.tobytes()
            buffer = Gst.Buffer.new_allocate(None, len(frame_bytes), None)
            buffer.fill(0, frame_bytes)

            res = appsrc.emit("push-buffer", buffer)
            if res != Gst.FlowReturn.OK:
                break
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        pipeline.set_state(Gst.State.NULL)
        cap.release()
