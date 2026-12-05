"""Where recordings live. Always a local folder, and a Cloud Storage bucket too when one is set.

Cloud Run forgets its disk when an instance stops, so the bucket is what makes calls last.
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("RECORDINGS_DIR", Path(__file__).parent.parent / "recordings"))
BUCKET = os.environ.get("RECORDINGS_BUCKET")
PREFIX = "calls/"
MARKER = "caller-spoke.wav"  # a call folder holding this file is complete

_bucket = None


def bucket():
    global _bucket
    if _bucket is None and BUCKET:
        from google.cloud import storage

        _bucket = storage.Client().bucket(BUCKET)
    return _bucket


def upload(call_id: str) -> None:
    if not bucket():
        return
    for path in (ROOT / call_id).iterdir():
        if path.is_file():
            bucket().blob(f"{PREFIX}{call_id}/{path.name}").upload_from_filename(str(path))


def put(call_id: str, name: str) -> None:
    """Save one file of a call to the bucket."""
    if bucket():
        bucket().blob(f"{PREFIX}{call_id}/{name}").upload_from_filename(str(ROOT / call_id / name))


def fetch(call_id: str) -> bool:
    """Make sure the call's files are on local disk. False if the call does not exist."""
    folder = ROOT / call_id
    if (folder / MARKER).exists():
        return True
    if not bucket():
        return False
    blobs = list(bucket().list_blobs(prefix=f"{PREFIX}{call_id}/"))
    if not any(b.name.endswith(MARKER) for b in blobs):
        return False
    folder.mkdir(parents=True, exist_ok=True)
    for blob in blobs:
        blob.download_to_filename(str(folder / blob.name.rsplit("/", 1)[1]))
    return True


def all_calls() -> dict[str, float]:
    """Call id -> when it was saved, from local disk and the bucket."""
    found: dict[str, float] = {}
    if ROOT.exists():
        for folder in ROOT.iterdir():
            if (folder / MARKER).exists():
                found[folder.name] = (folder / MARKER).stat().st_mtime
    if bucket():
        for blob in bucket().list_blobs(prefix=PREFIX):
            if blob.name.endswith("/" + MARKER):
                found.setdefault(blob.name.split("/")[1], blob.updated.timestamp())
    return found


def read_json(call_id: str, name: str):
    """One small JSON file of a call, from disk or the bucket, without fetching the audio."""
    import json

    path = ROOT / call_id / name
    if path.exists():
        return json.loads(path.read_text())
    if not bucket():
        return None
    blob = bucket().blob(f"{PREFIX}{call_id}/{name}")
    if not blob.exists():
        return None
    text = blob.download_as_text()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return json.loads(text)
