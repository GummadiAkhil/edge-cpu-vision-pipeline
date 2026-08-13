import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

"""
average latency of this pipeline is 12-13ms

"""

def start_video_feed(frame_width, frame_height, fps, device_node):

    # creating empty pipeline
    pipeline = Gst.Pipeline.new("pipeline")

    # creating elements
    input_source = Gst.ElementFactory.make("v4l2src", "source")
    # configuring souce element
    input_source.set_property("device", device_node)
    input_source.set_property("do-timestamp", True)
    input_source.set_property("io-mode", "mmap") # kernel to application buffers management menthod

    # creating capsfilter element and seting stream properties
    caps_filter = Gst.ElementFactory.make("capsfilter", "camera_caps")
    caps = Gst.Caps.from_string(
        f"image/jpeg, width={frame_width}, height={frame_height}, framerate={fps}/1"
    )
    caps_filter.set_property("caps", caps)

    # creating jpeg decoder element
    jpegdecoder = Gst.ElementFactory.make("jpegdec", "jpeg_decoder")


    # creating videoconverter element
    videoconverter = Gst.ElementFactory.make("videoconvert", "videoconvert")

    # capsfilter for jpecdec element
    dec_caps_filter = Gst.ElementFactory.make("capsfilter", "dec_caps")
    dec_caps = Gst.Caps.from_string(
        "video/x-raw, format=BGR"
    )
    dec_caps_filter.set_property("caps", dec_caps)


    # creating sink element
    appsink = Gst.ElementFactory.make("appsink", "app_sink")
    # configuring sink element
    appsink.set_property("sync", False)
    appsink.set_property("max-buffers", 1)
    appsink.set_property("drop", True)
    appsink.set_property("emit-signals", True)
    appsink.set_property("enable-last-sample", False)

    # adding elements to pipeline
    pipeline.add(input_source)
    pipeline.add(caps_filter)
    pipeline.add(jpegdecoder)
    pipeline.add(videoconverter)
    pipeline.add(dec_caps_filter)
    pipeline.add(appsink)

    # linking elemnets inside pipeline
    input_source.link(caps_filter)
    caps_filter.link(jpegdecoder)
    jpegdecoder.link(videoconverter)
    videoconverter.link(dec_caps_filter)
    dec_caps_filter.link(appsink)

    # changing state of the pipeline
    pipeline.set_state(Gst.State.PLAYING)

    return appsink, pipeline

if __name__ == "__main__":
    import numpy as np
    import cv2

    appsink, pipeline = start_video_feed(1280, 720, 30, "/dev/video0")

    while True:
        sample = appsink.emit("pull-sample")

        if sample is not None:
            GstBuffer = sample.get_buffer()


            caps = sample.get_caps()
            structure = caps.get_structure(0)
            width = structure.get_value("width")
            height = structure.get_value("height")
            format = structure.get_value("format")
            res, num, dem = structure.get_fraction("framerate")
            fps = num/dem

            success, map_info = GstBuffer.map(Gst.MapFlags.READ)

            if success:
                frame = np.ndarray(
                        (height, width, 3),
                        buffer=map_info.data,
                        dtype=np.uint8,
                )

                GstBuffer.unmap(map_info)

            else:
                print("failed")
        else:
            print("empty samples")

        cv2.imshow("frame", frame)
        res = cv2.waitKey(1)

        if res == ord("q"):
            cv2.destroyAllWindows()
            break
    