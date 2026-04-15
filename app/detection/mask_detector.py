import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

maskNet = load_model(r"C:\Users\samsung\Desktop\facedet\mask_detector.model")

def predict_mask(face):
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, (224, 224))
    face = img_to_array(face)
    face = preprocess_input(face)

    face = np.expand_dims(face, axis=0)

    pred = maskNet.predict(face, verbose=0)[0]

    (mask, withoutMask) = pred

    label = "Mask" if mask > withoutMask else "No Mask"
    confidence = max(mask, withoutMask)

    return label, confidence