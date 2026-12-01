"""Build identity shared by the API, /health and the extension's version check."""
from datetime import datetime, timezone

APP_VERSION = "0.5.0"
STARTED_AT = datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_info() -> dict:
    return {"version": APP_VERSION, "started_at": STARTED_AT}
