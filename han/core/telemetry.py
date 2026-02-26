from __future__ import annotations
import json
import os
from datetime import datetime, timezone


class Telemetry:
    def __init__(self, log_dir: str = "logs", episode_id: str = ""):
        self.episode_id = episode_id
        os.makedirs(log_dir, exist_ok=True)
        filename = f"{episode_id}.ndjson" if episode_id else "latest.ndjson"
        try:
            self._fh = open(os.path.join(log_dir, filename), "a", encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(f"Cannot open telemetry log '{filename}': {exc}") from exc

    def log(self, record: dict) -> None:
        entry = dict(record)
        entry["episode_id"] = self.episode_id
        entry["ts"] = datetime.now(timezone.utc).isoformat()
        self._fh.write(json.dumps(entry) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "Telemetry":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
