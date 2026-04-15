import cv2
from deepface import DeepFace
from app.recognition.embeddings import add_person

name = input("Enter name: ")

cap = cv2.VideoCapture(0)

print("Press 's' to capture")

while True:
    ret, frame = cap.read()
    cv2.imshow("Enroll", frame)

    if cv2.waitKey(1) & 0xFF == ord('s'):
        emb = DeepFace.represent(
            img_path=frame,
            model_name="Facenet",
            enforce_detection=False
        )[0]["embedding"]

        add_person(name, emb)
        print("Saved!")
        break

cap.release()
cv2.destroyAllWindows()