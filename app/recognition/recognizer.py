import numpy as np
from deepface import DeepFace
from app.recognition.embeddings import get_all_embeddings
from app.core.config import THRESHOLD

def get_embedding(face):
    emb = DeepFace.represent(
        img_path=face,
        model_name="Facenet",
        enforce_detection=False
    )[0]["embedding"]

    return np.array(emb)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def recognize(face):
    embedding = get_embedding(face)
    db = get_all_embeddings()

    best_match = "Unknown"
    best_score = -1

    for name, embeddings in db.items():
        for db_emb in embeddings:
            score = cosine_similarity(embedding, db_emb)

            if score > best_score:
                best_score = score
                best_match = name
    print(best_score)
    return best_match if best_score > THRESHOLD else "Unknown"