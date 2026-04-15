import cv2
import time
from app.services.pipeline import process_frame
from app.services.logger import log_event

cap = cv2.VideoCapture(0)

frame_count = 0
last_results = []
last_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    frame_count += 1

    if frame_count % 3 == 0:
        results, frame = process_frame(frame)
        last_results = results
    else:
        results = last_results

    for r in results:
        x, y, w, h = r["box"]

        if "confidence" in r:
            label = f"{r['identity']} | {r['mask']} ({r['confidence']*100:.1f}%)"
        else:
            label = f"{r['identity']} | {r['mask']}"

        color = (0,0,255) if r['mask']=="Mask" else (0,255,0)

        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
        cv2.putText(frame, label, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if time.time() - last_time > 1:
            log_event(r['identity'], r['mask'])
            last_time = time.time()

    cv2.imshow("SecureFace", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()