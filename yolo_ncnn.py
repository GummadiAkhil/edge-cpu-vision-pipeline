import ncnn
import cv2
import yaml
import numpy as np

class YOLO:
    def __init__(self):
        self.net = ncnn.Net()
        self.configure_ncnn()
        self.load_metadata()
        self.load_model()

    def configure_ncnn(self):
        self.net.opt.lightmode = True

        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_packed = True
        self.net.opt.use_fp16_arithmetic = True

        self.net.opt.num_threads = 4

    def load_metadata(self):
        # reading yaml file
        with open("./configs/yolo_config.yaml") as yaml_file:
            data = yaml.safe_load(yaml_file)
            self.class_dict = data['names']
            self.conf_score = data["model_confidence"]
            self.iou_threshold = data["iou_threshold"]
            self.model_size =data["model_imgsz"]
            self.models_path = data["models_folder_path"]
        

    def load_model(self):
        status = self.net.load_param(f"{self.models_path}/model.ncnn.param")
        if status == 0:
            print("model graph loaded sucesfully")
        else:
            print("model graph not loaded")

        status = self.net.load_model(f"{self.models_path}/model.ncnn.bin")
        if status == 0:
            print("model weights loaded sucesfully")
        else:
            print("model weights not loaded")

    def letterbox(self, frame):
        """
        Resizes the image by maintaing the image diemensions
        """
        h,w = frame.shape[:2]
        scale = min(self.model_size/w, self.model_size/h)

        new_w = int(w * scale)
        new_h = int(h * scale)

        resized_img = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        pad_w = self.model_size - new_w
        pad_h = self.model_size - new_h

        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        letterboxed_img = cv2.copyMakeBorder(
            resized_img, top, bottom, left, right, 
            cv2.BORDER_CONSTANT, value=(114,114,114)
        )

        return letterboxed_img, scale, (top, left)

    def preprocess(self, frame):
        letterbox_image, scale, padding = self.letterbox(frame)

        if not letterbox_image.flags['C_CONTIGUOUS']:
            letterbox_image = np.ascontiguousarray(letterbox_image)

        h,w = letterbox_image.shape[:2]

        # converts color space and also hwc - chw pixel foramt
        ncnn_mat = ncnn.Mat.from_pixels(
            letterbox_image, 
            ncnn.Mat.PixelType.PIXEL_BGR2RGB,
            w,h
        )

        mean_vals = [0.0, 0.0, 0.0]
        norm_vals = [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0]
        ncnn_mat.substract_mean_normalize(mean_vals, norm_vals)

        return ncnn_mat, scale, padding


    def inference(self, frame):
        frame_copy = frame.copy()
        try:
            ncnn_mat, scale, padding = self.preprocess(frame)

            # model inference
            ex = self.net.create_extractor()
            ex.input("in0", ncnn_mat)
            ret, output = ex.extract("out0")

            if ret == 0:
                final_output = self.postprocess(output, scale, padding)

                frame_copy = self.draw_detection(frame_copy, final_output)
               
        except Exception as e:
            print(e)

        finally:
            return frame_copy

    def postprocess(self, output, scale, padding):
        numpy_arr = output.numpy().T
        boxes = numpy_arr[:, :4]
        scores = numpy_arr[:, 4:]

        confidence_scores = np.max(scores, axis=1) # this retuens highest conf scores for each detection
        class_ids = np.argmax(scores, axis=1) # this highest conf socre index for each detection

        # threholding
        mask = confidence_scores > self.conf_score
        filtered_confidence_scores = confidence_scores[mask]
        filtered_class_ids = class_ids[mask]

        filtered_boxes = boxes[mask]
        
        # convering bbox(cxcywh) to (xywh) format
        if len(filtered_boxes) > 0:
            x_min = filtered_boxes[:,0] - (filtered_boxes[:,2]/2)
            y_min = filtered_boxes[:,1] - (filtered_boxes[:,3]/2)
            width = filtered_boxes[:,2]
            height = filtered_boxes[:,3]

            nms_bboxes = np.column_stack((x_min, y_min, width, height)).astype(int).tolist()
            nms_confidence_scores = filtered_confidence_scores.astype(float).tolist()
        else:
            nms_bboxes, nms_confidence_scores = [], []

        # applying nms
        indices = cv2.dnn.NMSBoxes(nms_bboxes, nms_confidence_scores, self.conf_score, self.iou_threshold)

        final_boxes = []
        final_score = []
        final_cls_ids = []

        if len(indices) > 0:
            for idx in indices:
                final_boxes.append(nms_bboxes[idx])
                final_score.append(nms_confidence_scores[idx])
                final_cls_ids.append(filtered_class_ids[idx])

        # undoing letterbox
        top_pad, left_pad = padding
        final_output = []

        for bbox, conf, class_id in zip(final_boxes, final_score, final_cls_ids):
            x_min, y_min, w, h = bbox

            x_max = x_min + w
            y_max = y_min + h

            # 1. Subtract padding (left padding from X, top padding from Y)
            x_min_orig = x_min - left_pad
            y_min_orig = y_min - top_pad
            x_max_orig = x_max - left_pad
            y_max_orig = y_max - top_pad

            # 2. Divide by your scale factor to revert to original pixel sizes
            x_min_orig /= scale
            y_min_orig /= scale
            x_max_orig /= scale
            y_max_orig /= scale

            # Convert to integers for clean drawing / processing steps
            final_output.append({
                "box": [int(x_min_orig), int(y_min_orig), int(x_max_orig), int(y_max_orig)],
                "confidence": float(conf),
                "class_id": int(class_id)
            })

        return final_output

    def draw_detection(self, frame, detections):
        for detection in detections:
            bbox = detection["box"]
            x1,y1,x2,y2 = bbox

            class_id = detection["class_id"]
            class_name = self.class_dict[class_id]
            confidence_score = detection["confidence"]

            cv2.rectangle(frame, (x1,y1), (x2,y2),(255,0,0), 2)
            cv2.putText(frame, str(class_name), (x1, y1-10), cv2.FONT_HERSHEY_PLAIN, 1, (0,255,0), 2, cv2.LINE_4)
            # cv2.putText(frame, f"conf: {confidence_score:.2f}", (x2, y1-10), cv2.FONT_HERSHEY_PLAIN, 1, (0,0,255), 1, cv2.LINE_4)

        return frame
        
        