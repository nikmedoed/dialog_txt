from __future__ import annotations

import errno
import json
import os
import re
import shutil
import tempfile
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Iterator

from .config import (
    DESKTOP_FILE_NAME,
    DESKTOP_TRANSCRIPT_FILE_NAME,
    METADATA_FILE_NAME,
    MIC_FILE_NAME,
    MIX_FILE_NAME,
    MIC_TRANSCRIPT_FILE_NAME,
    MIX_TRANSCRIPT_FILE_NAME,
    RECORDINGS_ROOT,
    TRANSCRIPT_FILE_NAME,
)

_recordings_root = RECORDINGS_ROOT


def set_recordings_root(path: Path | str | None) -> Path:
    global _recordings_root
    value = str(path or "").strip()
    _recordings_root = Path(value).expanduser().resolve() if value else RECORDINGS_ROOT
    return _recordings_root


def recordings_root() -> Path:
    return _recordings_root


def ensure_recordings_root() -> None:
    _recordings_root.mkdir(parents=True, exist_ok=True)
    migrate_legacy_layout()
    migrate_flat_old_names()


def create_session_dir(now: datetime | None = None) -> tuple[datetime, Path]:
    created_at = now or datetime.now()
    base_name = created_at.strftime("%Y-%m-%d_%H-%M-%S")
    session_dir = _recordings_root / base_name
    suffix = 1
    while session_dir.exists():
        session_dir = _recordings_root / f"{base_name}_{suffix}"
        suffix += 1
    session_dir.mkdir(parents=True, exist_ok=True)
    return created_at, session_dir


def recording_staging_root() -> Path:
    local_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_data) if local_data else Path.home() / ".local" / "state"
    return base / "dialog_txt" / "recording-staging"


def create_staged_session(destination: Path) -> tuple[datetime, Path, BinaryIO]:
    staging_root = recording_staging_root()
    staging_root.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now()
    workspace = Path(tempfile.mkdtemp(prefix="recording-", dir=staging_root))
    session_dir = workspace / created_at.strftime("%Y-%m-%d_%H-%M-%S")
    session_dir.mkdir()
    lock = _lock_staging_workspace(workspace)
    try:
        manifest = workspace / "destination.tmp"
        with manifest.open("w", encoding="utf-8") as stream:
            json.dump(str(destination.absolute()), stream)
            stream.flush()
            os.fsync(stream.fileno())
        manifest.replace(workspace / "destination.json")
    except OSError:
        lock.close()
        raise
    return created_at, session_dir, lock


def _lock_staging_workspace(workspace: Path) -> BinaryIO:
    # The OS releases the lock when the recording process exits.
    lock = (workspace / "recording.lock").open("a+b")
    try:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise
    return lock


def clean_staging_workspace(workspace: Path) -> None:
    # After successful delivery or startup cleanup, no session directory remains.
    with suppress(OSError):
        if any(child.is_dir() for child in workspace.iterdir()):
            return
        for name in ("destination.json", "destination.tmp", "recording.lock"):
            (workspace / name).unlink(missing_ok=True)
        workspace.rmdir()


def _rename_completed_session(source: Path, destination: Path, name: str) -> Path:
    suffix = 0
    while True:
        target = destination / (f"{name}_{suffix}" if suffix else name)
        if not target.exists() and not target.is_symlink():
            try:
                return source.rename(target)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
        suffix += 1


def duplicate_session(session: Path) -> Path:
    with tempfile.TemporaryDirectory(prefix="_duplicate_", dir=session.parent) as workspace:
        copy = Path(workspace) / "session"
        shutil.copytree(session, copy)
        metadata = read_session_metadata(copy)
        if "recording_id" in metadata or "transcription_batch" in metadata:
            metadata.pop("recording_id", None)
            metadata.pop("transcription_batch", None)
            write_session_metadata(copy, metadata)
        return _rename_completed_session(copy, session.parent, f"{session.name}_copy")


def publish_staged_session(session_dir: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    recording_id = session_dir.parent.name
    for target in destination.glob(f"{session_dir.name}*"):
        if read_session_metadata(target).get("recording_id") == recording_id:
            shutil.rmtree(session_dir, ignore_errors=True)
            return target

    metadata = read_session_metadata(session_dir)
    metadata["recording_id"] = recording_id
    _write_staged_metadata(session_dir, metadata)
    try:
        published = _rename_completed_session(session_dir, destination, session_dir.name)
    except OSError as exc:
        if exc.errno != errno.EXDEV and getattr(exc, "winerror", None) != 17:
            raise
        # Keep incomplete copies out of the session list and retain the source
        # until the copy has been published under its final name.
        copy_dir = destination / f"_publishing_{recording_id}"
        if copy_dir.exists():
            shutil.rmtree(copy_dir)
        copy_dir.mkdir()
        try:
            shutil.copytree(session_dir, copy_dir, dirs_exist_ok=True)
            published = _rename_completed_session(copy_dir, destination, session_dir.name)
        finally:
            if copy_dir.exists():
                shutil.rmtree(copy_dir, ignore_errors=True)
    if session_dir.exists():
        shutil.rmtree(session_dir, ignore_errors=True)
    return published


def recover_staged_sessions() -> Iterator[tuple[Path, Path | None, Exception | None]]:
    """Yield a local path, its published path, and any recovery error."""
    root = recording_staging_root()
    if not root.exists():
        return
    for workspace in root.iterdir():
        if not workspace.is_dir():
            continue
        manifest = workspace / "destination.json"
        if not manifest.is_file():
            # Earlier builds did not save the original destination.
            if not workspace.name.startswith("recording-"):
                for session in workspace.iterdir():
                    if session.is_dir():
                        yield session, None, None
            continue
        try:
            lock = _lock_staging_workspace(workspace)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN) and getattr(error, "winerror", None) != 33:
                yield workspace, None, error
            continue
        with lock:
            for session in workspace.iterdir():
                if not session.is_dir():
                    continue
                try:
                    destination = Path(json.loads(manifest.read_text(encoding="utf-8")))
                    if not destination.is_absolute():
                        raise ValueError("Expected an absolute recordings path")
                    if not any((session / name).is_file() for name in (MIC_FILE_NAME, DESKTOP_FILE_NAME, MIX_FILE_NAME)):
                        continue
                    metadata = read_session_metadata(session)
                    if not metadata.get("ended_at"):
                        metadata["interrupted"] = True
                        _write_staged_metadata(session, metadata)
                    published = publish_staged_session(session, destination)
                except (OSError, ValueError, TypeError) as error:
                    yield session, None, error
                else:
                    yield session, published, None
        clean_staging_workspace(workspace)


def discard_failed_session(session_dir: Path, *, parent: Path | None = None) -> None:
    """Remove only files owned by a newly created, unsuccessful recording."""
    session_dir = session_dir.resolve()
    if session_dir.parent != (parent or recordings_root()).resolve():
        raise ValueError("Failed session is outside the recordings directory")
    for name in (MIC_FILE_NAME, DESKTOP_FILE_NAME, MIX_FILE_NAME, METADATA_FILE_NAME):
        (session_dir / name).unlink(missing_ok=True)
    # Avoid recursively deleting anything unexpected in the session.
    session_dir.rmdir()


def write_initial_metadata(
    session_dir: Path,
    created_at: datetime,
    mic_name: str,
    desktop_source: str,
) -> None:
    payload = {
        "created_at": created_at.isoformat(timespec="milliseconds"),
        "mic_name": mic_name,
        "desktop_source": desktop_source,
    }
    (session_dir / METADATA_FILE_NAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def update_session_metadata(session_dir: Path, duration_seconds: int, ended_at: float | None = None) -> None:
    meta_path = session_dir / METADATA_FILE_NAME
    payload = {}
    if meta_path.exists():
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
    end = datetime.fromtimestamp(ended_at) if ended_at is not None else datetime.now()
    payload["ended_at"] = end.isoformat(timespec="seconds")
    payload["duration_seconds"] = duration_seconds
    _write_staged_metadata(session_dir, payload)


def resolve_track_paths(session_dir: Path) -> tuple[Path | None, Path | None]:
    mic_candidate = session_dir / MIC_FILE_NAME
    desktop_candidate = session_dir / DESKTOP_FILE_NAME
    mic_path = mic_candidate if mic_candidate.exists() else None
    desktop_path = desktop_candidate if desktop_candidate.exists() else None
    return mic_path, desktop_path


def is_session_dir(session_dir: Path) -> bool:
    if not session_dir.is_dir():
        return False
    for file_name in (MIC_FILE_NAME, DESKTOP_FILE_NAME, TRANSCRIPT_FILE_NAME, METADATA_FILE_NAME):
        if (session_dir / file_name).exists():
            return True
    return False


def _is_legacy_date_dir(path: Path) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", path.name))


def migrate_legacy_layout() -> None:
    if not _recordings_root.exists():
        return

    for date_dir in _recordings_root.iterdir():
        if not date_dir.is_dir() or not _is_legacy_date_dir(date_dir):
            continue

        moved_any = False
        for session_dir in date_dir.iterdir():
            if not is_session_dir(session_dir):
                continue

            target = _recordings_root / session_dir.name
            if target.exists():
                suffix = 1
                while (_recordings_root / f"{session_dir.name}_{suffix}").exists():
                    suffix += 1
                target = _recordings_root / f"{session_dir.name}_{suffix}"
            session_dir.rename(target)
            moved_any = True

        if moved_any and not any(date_dir.iterdir()):
            date_dir.rmdir()


def migrate_flat_old_names() -> None:
    if not _recordings_root.exists():
        return

    for session_dir in _recordings_root.iterdir():
        if not session_dir.is_dir():
            continue

        match = re.fullmatch(r"(?P<date>\d{8})_(?P<time>\d{6})(?:_(?P<suffix>\d+))?", session_dir.name)
        if not match:
            continue

        try:
            dt = datetime.strptime(
                f"{match.group('date')}_{match.group('time')}",
                "%Y%m%d_%H%M%S",
            )
        except ValueError:
            continue

        base_name = dt.strftime("%Y-%m-%d_%H-%M-%S")
        suffix = match.group("suffix")
        target_name = f"{base_name}_{suffix}" if suffix else base_name
        target = _recordings_root / target_name

        if target == session_dir:
            continue

        if target.exists():
            idx = 1
            while (_recordings_root / f"{base_name}_{idx}").exists():
                idx += 1
            target = _recordings_root / f"{base_name}_{idx}"
        session_dir.rename(target)


def transcript_path(session_dir: Path) -> Path:
    return session_dir / TRANSCRIPT_FILE_NAME


def debug_transcript_path(session_dir: Path, transcript_kind: str) -> Path:
    mapping = {
        "mic": MIC_TRANSCRIPT_FILE_NAME,
        "desktop": DESKTOP_TRANSCRIPT_FILE_NAME,
        "mix": MIX_TRANSCRIPT_FILE_NAME,
    }
    try:
        file_name = mapping[transcript_kind]
    except KeyError as exc:
        raise ValueError(f"Unsupported transcript kind: {transcript_kind}") from exc
    return session_dir / file_name


def read_session_metadata(session_dir: Path) -> dict:
    meta_path = session_dir / METADATA_FILE_NAME
    if not meta_path.exists():
        return {}
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return payload if isinstance(payload, dict) else {}


def write_session_metadata(session_dir: Path, payload: dict) -> None:
    meta_path = session_dir / METADATA_FILE_NAME
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_staged_metadata(session_dir: Path, payload: dict) -> None:
    temporary = session_dir / "meta.json.tmp"
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(session_dir / METADATA_FILE_NAME)


def mark_transcription_batch(session_dir: Path, batch_id: str) -> None:
    payload = read_session_metadata(session_dir)
    payload["transcription_batch"] = batch_id
    write_session_metadata(session_dir, payload)


def latest_transcription_batch_sessions(sessions: list[Path]) -> set[Path]:
    batches = {
        session: batch
        for session in sessions
        if transcript_path(session).is_file()
        and isinstance(batch := read_session_metadata(session).get("transcription_batch"), str)
        and batch
    }
    latest = max(batches.values(), default=None)
    return {session for session, batch in batches.items() if batch == latest}


def read_session_language(session_dir: Path, fallback: str) -> str:
    value = read_session_metadata(session_dir).get("language")
    return value.strip() if isinstance(value, str) and value.strip() else fallback


def write_session_language(session_dir: Path, language: str) -> None:
    language = language.strip()
    if not language:
        raise ValueError("Language cannot be empty")
    payload = read_session_metadata(session_dir)
    payload["language"] = language
    write_session_metadata(session_dir, payload)


def read_session_alias(session_dir: Path) -> str:
    payload = read_session_metadata(session_dir)
    return " ".join(str(payload.get("short_name", "")).split())


def write_session_alias(session_dir: Path, alias: str) -> None:
    normalized_alias = " ".join(alias.split())
    payload = read_session_metadata(session_dir)
    if normalized_alias:
        payload["short_name"] = normalized_alias
    else:
        payload.pop("short_name", None)
    write_session_metadata(session_dir, payload)


def discover_sessions() -> list[Path]:
    if not _recordings_root.exists():
        return []

    result = [
        child
        for child in _recordings_root.iterdir()
        if not child.name.startswith("_") and is_session_dir(child)
    ]
    result.sort(reverse=True)
    return result


def session_title(session_dir: Path) -> str:
    stamp = session_dir.name
    candidates = [stamp]
    if re.fullmatch(r".+_\d+", stamp):
        candidates.append(stamp.rsplit("_", 1)[0])

    for candidate in candidates:
        for fmt in ("%Y-%m-%d_%H-%M-%S", "%Y%m%d_%H%M%S"):
            try:
                dt = datetime.strptime(candidate, fmt)
                return dt.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
    return stamp
