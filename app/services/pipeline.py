from app.detection.face_detetctor import detect_faces
from app.detection.mask_detector import predict_mask
from app.recognition.recognizer import recognize
from app.utils.image_utils import enhance_low_light

def process_frame(frame):
    #frame = enhance_low_light(frame)

    faces = detect_faces(frame)
    results = []

    for face in faces:
        x, y, w, h = face['box']
        x, y = abs(x), abs(y)

        face_img = frame[y:y+h, x:x+w]

        if face_img is None or face_img.size == 0:
            continue

        mask, confidence = predict_mask(face_img)
        identity = recognize(face_img)

        results.append({
            "box": (x, y, w, h),
            "mask": mask,
            "identity": identity
        })

    return results, frame