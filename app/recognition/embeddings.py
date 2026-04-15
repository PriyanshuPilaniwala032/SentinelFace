import json
import numpy as np
from app.core.config import EMBEDDING_DB

def load_db():
    try:
        with open(EMBEDDING_DB, "r") as f:
            return json.load(f)
    except:
        return {}

def save_db(db):
    with open(EMBEDDING_DB, "w") as f:
        json.dump(db, f)

def add_person(name, embedding):
    db = load_db()

    if isinstance(embedding, np.ndarray):
        embedding = embedding.tolist()

    if name in db:
        db[name].append(embedding)
    else:
        db[name] = [embedding]

    save_db(db)

def get_all_embeddings():
    db = load_db()

    return {
        name: [np.array(e) for e in embeddings]
        for name, embeddings in db.items()
    }