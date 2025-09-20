import cv2, mediapipe as mp
import numpy as np

mp_face_detection = mp.solutions.face_detection

def crop_face(image):
    h, w, _ = image.shape
    with mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5) as face_det:
        results = face_det.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not results.detections:
            return None
        
        det = results.detections[0]
        bbox = det.location_data.relative_bounding_box
        x1, y1 = int(bbox.xmin * w), int(bbox.ymin * h)
        x2, y2 = x1 + int(bbox.width * w), y1 + int(bbox.height * h)

        crop = image[max(0,y1-20):min(h,y2+20), max(0,x1-20):min(w,x2+20)]
        crop = cv2.resize(crop, (512,512))
        return crop
