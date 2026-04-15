import datetime
from app.core.config import LOG_FILE

def log_event(identity, mask):
    with open(LOG_FILE, "a") as f:
        f.write(f"{datetime.datetime.now()} | {identity} | {mask}\n")