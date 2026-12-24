"""File protocol shared by the VLC Lua scripts and the daemon.

All files are UTF-8 ``key=value`` lines (see DESIGN.md, "File protocol").  Writers
always write a temporary file and atomically rename it over the target; readers are
tolerant (ignore blank lines, comments, unknown keys, a UTF-8 BOM and CRLF endings).
"""

from __future__ import annotations

import os
import re
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .config import normalize_mode

PROTOCOL_VERSION = 1

REQUEST_SUFFIX = ".req"
STATUS_SUFFIX = ".status"
TMP_SUFFIX = ".tmp"

REQUESTS_DIR = "requests"
JOBS_DIR = "jobs"
OUT_DIR = "out"
HEARTBEAT_FILE = "heartbeat"
CONTROL_FILE = "control"
CLEAR_CACHE_FILE = "clear_cache"  # extension → daemon: delete the stored results
INTF_STATE_FILE = "intf_state"

# "miss": answer to a cache_only request that has no applied cached result.
STATES = ("queued", "running", "done", "error", "miss")

_ID_RE = re.compile(r"^[0-9A-Za-z_-]{1,128}$")
_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
# C0 control characters (incl. CR/LF/TAB), DEL and the Unicode line/paragraph separators.
_CTRL_RE = re.compile("[\x00-\x1f\x7f  \x85]")


class ProtocolError(ValueError):
    """Raised for malformed protocol data (bad id, bad key...)."""


# --------------------------------------------------------------------------- helpers


def is_valid_id(value: str) -> bool:
    """True if *value* is a safe job id (``[0-9A-Za-z_-]+``; no path components)."""
    return isinstance(value, str) and bool(_ID_RE.match(value))


def validate_id(value: str) -> str:
    if not is_valid_id(value):
        raise ProtocolError(f"invalid job id: {value!r}")
    return value


def sanitize_value(value: object) -> str:
    """Render *value* as a single protocol line value.

    Newlines and other control characters become spaces; booleans become ``1``/``0``;
    ``None`` becomes the empty string.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    text = str(value)
    return _CTRL_RE.sub(" ", text)


def format_kv(data: Mapping[str, object]) -> str:
    lines = []
    for key, value in data.items():
        if not _KEY_RE.match(key):
            raise ProtocolError(f"invalid key: {key!r}")
        lines.append(f"{key}={sanitize_value(value)}")
    return "\n".join(lines) + "\n"


def parse_kv(text: str) -> dict[str, str]:
    """Parse ``key=value`` lines.  Later duplicates win.  Never raises."""
    result: dict[str, str] = {}
    if text.startswith("﻿"):
        text = text[1:]
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";")):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key:
            continue
        result[key] = value.strip(" \t")
    return result


def read_kv(path: str | os.PathLike[str]) -> dict[str, str] | None:
    """Read a key=value file.  Returns ``None`` if it does not exist / is unreadable.

    On Windows the open can transiently fail while a writer replaces the file; retry
    briefly, so a file that is there is not reported as missing.
    """
    for attempt in range(5):
        if attempt:
            time.sleep(0.01)
        try:
            data = Path(path).read_bytes()
        except PermissionError:
            continue
        except OSError:
            return None
        return parse_kv(data.decode("utf-8", errors="replace"))
    return None


def write_text_atomic(path: str | os.PathLike[str], text: str, retries: int = 10) -> None:
    """Write *text* (UTF-8) to *path* atomically: temp file in same dir + ``os.replace``.

    On Windows the replace can transiently fail while a reader holds the target open;
    retry a few times.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=TMP_SUFFIX, dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
            fh.flush()
        delay = 0.02
        for attempt in range(retries):
            try:
                os.replace(tmp_name, target)
                break
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 0.5)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_kv(path: str | os.PathLike[str], data: Mapping[str, object]) -> None:
    write_text_atomic(path, format_kv(data))


def _to_int(value: str | None, default: int | None) -> int | None:
    if value is None or value.strip() == "":
        return default
    try:
        return int(float(value.strip()))
    except ValueError:
        return default


def _to_float(value: str | None, default: float | None) -> float | None:
    if value is None or value.strip() == "":
        return default
    try:
        return float(value.strip())
    except ValueError:
        return default


def _to_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def media_path_from_value(value: str) -> str:
    """Accept either a plain path or a ``file://`` URI (decoded to a local path)."""
    value = value.strip()
    if value.lower().startswith("file://"):
        parts = urlsplit(value)
        path = unquote(parts.path)
        if parts.netloc and parts.netloc.lower() != "localhost":
            path = f"//{parts.netloc}{path}"  # UNC share
        if os.name == "nt" and re.match(r"^/[A-Za-z]:", path):
            path = path[1:]
        if os.name == "nt":
            path = path.replace("/", "\\")
        return path
    return value


# --------------------------------------------------------------------------- dataclasses


@dataclass
class Request:
    """``<q>/requests/<id>.req`` (Lua -> daemon)."""

    id: str
    media: str
    audio_index: int = 0
    sub_index: int | None = None
    sub_path: str = ""
    # Number of subtitle tracks VLC lists, our synced ones excluded (None: an older
    # intf did not send it). Tells the daemon whether VLC has files it doesn't expect.
    sub_count: int | None = None
    # How many of those showed up after the video opened (files the user added, which
    # VLC lists last); None: unknown (an older intf, the extension, or the intf did not
    # see the video open). See DESIGN.md "External subs".
    sub_added: int | None = None
    # VLC's subtitle autodetection settings for this video (sub-autodetect-file,
    # -fuzzy, -path) and its LC_COLLATE locale, so the daemon can work out which
    # subtitle files VLC loaded by itself and in which order (None: not sent).
    sub_autodetect: bool | None = None
    sub_fuzzy: int | None = None
    sub_paths: str | None = None
    sub_collate: str | None = None
    # VLC's sub-file variable (the --sub-file or the Open dialog's subtitle file): ""
    # for none, None if not sent.
    sub_file: str | None = None
    # How many subtitle tracks VLC may load as the video opens from the playlist
    # item's earlier plays (files added then, our synced ones included) and its
    # input-slave option, and how many it surely does (our synced files of earlier
    # plays that still exist); None: unknown.
    sub_earlier: int | None = None
    sub_earlier_min: int | None = None
    # How many closed-caption tracks VLC lists (it makes them from the video as it
    # decodes it); left out of sub_index, sub_count and sub_added. None: not sent, so
    # they are counted.
    sub_cc: int | None = None
    audio_label: str = ""
    sub_label: str = ""
    force: bool = False
    # Optional sync mode override ("fast" | "thorough" | "exhaustive"); "" = config's.
    mode: str = ""
    # Only answer from the result cache: a done status for an applied cached result,
    # else state "miss" (the intf asks this while it holds off right after a file
    # opens). Never queued, never syncs.
    cache_only: bool = False
    version: int = PROTOCOL_VERSION

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "version": self.version,
            "id": self.id,
            "media": self.media,
            "audio_index": self.audio_index,
            "audio_label": self.audio_label,
            "sub_index": "" if self.sub_index is None else self.sub_index,
            "sub_label": self.sub_label,
            "sub_path": self.sub_path,
            "force": self.force,
        }
        if self.sub_count is not None:
            out["sub_count"] = self.sub_count
        if self.sub_added is not None:
            out["sub_added"] = self.sub_added
        if self.sub_autodetect is not None:
            out["sub_autodetect"] = self.sub_autodetect
        if self.sub_fuzzy is not None:
            out["sub_fuzzy"] = self.sub_fuzzy
        if self.sub_paths is not None:
            out["sub_paths"] = self.sub_paths
        if self.sub_collate:
            out["sub_collate"] = self.sub_collate
        if self.sub_file is not None:
            out["sub_file"] = self.sub_file
        if self.sub_earlier is not None:
            out["sub_earlier"] = self.sub_earlier
        if self.sub_earlier_min is not None:
            out["sub_earlier_min"] = self.sub_earlier_min
        if self.sub_cc is not None:
            out["sub_cc"] = self.sub_cc
        mode = normalize_mode(self.mode)
        if mode:
            out["mode"] = mode
        if self.cache_only:
            out["cache_only"] = True
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, str], fallback_id: str | None = None) -> Request:
        """Build a request from parsed key/values.

        Raises ``ProtocolError`` if the id is invalid or the media path missing.
        """
        req_id = (data.get("id") or "").strip()
        if not is_valid_id(req_id):
            if fallback_id is not None and is_valid_id(fallback_id):
                req_id = fallback_id
            else:
                raise ProtocolError(f"invalid job id: {req_id!r}")
        media = media_path_from_value(data.get("media") or "")
        if not media:
            raise ProtocolError("request has no media path")
        audio_index = _to_int(data.get("audio_index"), 0)
        sub_index = _to_int(data.get("sub_index"), None)
        if sub_index is not None and sub_index < 0:
            sub_index = None
        sub_path = data.get("sub_path") or ""
        if sub_path:
            sub_path = media_path_from_value(sub_path)
        sub_count = _to_int(data.get("sub_count"), None)
        if sub_count is not None and sub_count < 0:
            sub_count = None
        sub_added = _to_int(data.get("sub_added"), None)
        if sub_added is not None and sub_added < 0:
            sub_added = None
        autodetect = (data.get("sub_autodetect") or "").strip()
        earlier = _to_int(data.get("sub_earlier"), None)
        earlier_min = _to_int(data.get("sub_earlier_min"), None)
        if earlier is None or earlier < 0 or earlier_min is None or not 0 <= earlier_min <= earlier:
            earlier = earlier_min = None  # both or neither
        sub_cc = _to_int(data.get("sub_cc"), None)
        if sub_cc is not None and sub_cc < 0:
            sub_cc = None
        return cls(
            id=req_id,
            media=media,
            audio_index=max(0, audio_index or 0),
            sub_index=sub_index,
            sub_path=sub_path,
            sub_count=sub_count,
            sub_added=sub_added,
            sub_autodetect=_to_bool(autodetect) if autodetect else None,
            sub_fuzzy=_to_int(data.get("sub_fuzzy"), None),
            sub_paths=data.get("sub_paths"),  # "" is a value: no subfolders
            sub_collate=(data.get("sub_collate") or "").strip() or None,
            sub_file=data.get("sub_file"),  # "" is a value: no file given at startup
            sub_earlier=earlier,
            sub_earlier_min=earlier_min,
            sub_cc=sub_cc,
            audio_label=data.get("audio_label") or "",
            sub_label=data.get("sub_label") or "",
            force=_to_bool(data.get("force")),
            mode=normalize_mode(data.get("mode")) or "",  # unknown modes are ignored
            cache_only=_to_bool(data.get("cache_only")),
            version=_to_int(data.get("version"), PROTOCOL_VERSION) or PROTOCOL_VERSION,
        )


@dataclass
class Status:
    """``<q>/jobs/<id>.status`` (daemon -> Lua)."""

    id: str
    state: str = "queued"
    progress: float = 0.0
    message: str = ""
    output: str | None = None
    applied: bool | None = None
    method: str | None = None
    offset: float | None = None
    scale: float | None = None
    confidence: float | None = None
    time: float | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "id": self.id,
            "state": self.state,
            "progress": f"{max(0.0, min(1.0, float(self.progress))):.3f}",
            "message": self.message,
        }
        if self.output is not None:
            out["output"] = self.output
        if self.applied is not None:
            out["applied"] = self.applied
        if self.method is not None:
            out["method"] = self.method
        if self.offset is not None:
            out["offset"] = f"{self.offset:.3f}"
        if self.scale is not None:
            out["scale"] = f"{self.scale:.6f}"
        if self.confidence is not None:
            out["confidence"] = f"{self.confidence:.3f}"
        out["time"] = int(self.time if self.time is not None else time.time())
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, str]) -> Status:
        applied = data.get("applied")
        return cls(
            id=data.get("id", ""),
            state=data.get("state", "queued"),
            progress=_to_float(data.get("progress"), 0.0) or 0.0,
            message=data.get("message", ""),
            output=data.get("output") or None,
            applied=None if applied in (None, "") else _to_bool(applied),
            method=data.get("method") or None,
            offset=_to_float(data.get("offset"), None),
            scale=_to_float(data.get("scale"), None),
            confidence=_to_float(data.get("confidence"), None),
            time=_to_float(data.get("time"), None),
        )


@dataclass
class Heartbeat:
    """``<q>/heartbeat`` (daemon)."""

    time: float
    pid: int
    version: str
    # the result cache setting of config.ini (None: unknown); the extension's toggle,
    # stored in <q>/control, overrides it
    cache: bool | None = None

    def to_dict(self) -> dict[str, object]:
        d: dict[str, object] = {"time": int(self.time), "pid": self.pid, "version": self.version}
        if self.cache is not None:
            d["cache"] = "on" if self.cache else "off"
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, str]) -> Heartbeat:
        cache = (data.get("cache") or "").strip().lower()
        return cls(
            time=_to_float(data.get("time"), 0.0) or 0.0,
            pid=_to_int(data.get("pid"), 0) or 0,
            version=data.get("version", ""),
            cache={"on": True, "off": False}.get(cache),
        )

    def age(self, now: float | None = None) -> float:
        return (time.time() if now is None else now) - self.time


# --------------------------------------------------------------------------- file helpers


def request_path(queue_dir: str | os.PathLike[str], req_id: str) -> Path:
    return Path(queue_dir) / REQUESTS_DIR / f"{validate_id(req_id)}{REQUEST_SUFFIX}"


def status_path(queue_dir: str | os.PathLike[str], req_id: str) -> Path:
    return Path(queue_dir) / JOBS_DIR / f"{validate_id(req_id)}{STATUS_SUFFIX}"


def write_request(queue_dir: str | os.PathLike[str], request: Request) -> Path:
    path = request_path(queue_dir, request.id)
    write_kv(path, request.to_dict())
    return path


def read_request(path: str | os.PathLike[str]) -> Request:
    data = read_kv(path)
    if data is None:
        raise ProtocolError(f"cannot read request {path}")
    stem = Path(path).name
    if stem.endswith(REQUEST_SUFFIX):
        stem = stem[: -len(REQUEST_SUFFIX)]
    return Request.from_dict(data, fallback_id=stem)


def write_status(queue_dir: str | os.PathLike[str], status: Status) -> Path:
    path = status_path(queue_dir, status.id)
    write_kv(path, status.to_dict())
    return path


def read_status(queue_dir: str | os.PathLike[str], req_id: str) -> Status | None:
    data = read_kv(status_path(queue_dir, req_id))
    return None if data is None else Status.from_dict(data)


def write_heartbeat(queue_dir: str | os.PathLike[str], heartbeat: Heartbeat) -> None:
    write_kv(Path(queue_dir) / HEARTBEAT_FILE, heartbeat.to_dict())


def read_heartbeat(queue_dir: str | os.PathLike[str]) -> Heartbeat | None:
    data = read_kv(Path(queue_dir) / HEARTBEAT_FILE)
    return None if data is None else Heartbeat.from_dict(data)
