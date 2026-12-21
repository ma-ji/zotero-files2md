"""Incremental sync state manifest for ``zotero_files2md``."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .utils import get_logger

if TYPE_CHECKING:
    from .models import AttachmentMetadata
    from .settings import ExportSettings

logger = get_logger()

STATE_SCHEMA_VERSION = 1


@dataclass(slots=True)
class StateItem:
    """Recorded export outcome for a single Zotero attachment."""

    output: str
    status: Literal["converted", "failed"]
    version: int | None = None
    md5: str | None = None
    error: str | None = None


@dataclass(slots=True)
class ScopeState:
    """Incremental sync state scoped to one library/collection/filter/output configuration."""

    last_version: int | None = None
    items: dict[str, StateItem] = field(default_factory=dict)


def default_state_path() -> Path:
    """Return the default cache path for the incremental sync manifest."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return base / "zotero-files2md" / "state.json"


def compute_scope_key(settings: "ExportSettings") -> str:
    """Compute a deterministic scope identifier for ``settings``."""
    payload = {
        "output_dir": str(settings.output_dir.resolve()),
        "library_type": settings.library_type,
        "library_id": settings.library_id,
        "collections": sorted(settings.collections),
        "tags": sorted(tag.lower() for tag in settings.tags),
        "reference_folder_name": settings.reference_folder_name,
        "content_types": sorted(settings.content_types),
        "allowed_extensions": sorted(settings.allowed_extensions),
        "excluded_extensions": sorted(settings.excluded_extensions),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def find_missing_local_keys(scope: ScopeState, output_dir: Path) -> list[str]:
    """Return attachment keys previously converted whose output file is now missing."""
    missing: list[str] = []
    for key, item in scope.items.items():
        if item.status != "converted":
            continue
        target = output_dir / item.output
        if not target.exists():
            missing.append(key)
    return missing


def has_remote_content_changed(
    attachment: "AttachmentMetadata",
    prev: StateItem | None,
) -> bool:
    """Return True if the remote Zotero attachment content/version advanced past ``prev``."""
    if prev is None:
        return False
    if attachment.md5 and prev.md5 and attachment.md5 != prev.md5:
        return True
    if (
        attachment.version is not None
        and prev.version is not None
        and attachment.version > prev.version
    ):
        return True
    return False


class ExportStateStore:
    """JSON-backed manifest storing Zotero ``since`` versions and per-attachment outcomes."""

    def __init__(self, scopes: dict[str, ScopeState] | None = None) -> None:
        self._scopes: dict[str, ScopeState] = {} if scopes is None else scopes

    @classmethod
    def load(cls, path: Path) -> "ExportStateStore":
        """Load state from ``path``, returning an empty store if missing or corrupted."""
        if not path.exists():
            return cls()
        try:
            raw_text = path.read_text(encoding="utf-8")
            if not raw_text.strip():
                return cls()
            data = json.loads(raw_text)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Ignoring unreadable state manifest %s: %s", path, exc)
            return cls()

        if not isinstance(data, dict) or data.get("schema_version") != STATE_SCHEMA_VERSION:
            logger.warning("Ignoring incompatible state manifest %s", path)
            return cls()

        raw_scopes = data.get("scopes")
        if not isinstance(raw_scopes, dict):
            return cls()

        scopes: dict[str, ScopeState] = {}
        for scope_key, raw_scope in raw_scopes.items():
            if not isinstance(raw_scope, dict):
                continue
            raw_last_version = raw_scope.get("last_version")
            last_version = (
                int(raw_last_version)
                if isinstance(raw_last_version, int) and not isinstance(raw_last_version, bool)
                else None
            )
            items: dict[str, StateItem] = {}
            raw_items = raw_scope.get("items")
            if isinstance(raw_items, dict):
                for att_key, raw_item in raw_items.items():
                    if not isinstance(raw_item, dict):
                        continue
                    output = raw_item.get("output")
                    status = raw_item.get("status")
                    if not isinstance(output, str) or status not in ("converted", "failed"):
                        continue
                    raw_ver = raw_item.get("version")
                    version = (
                        int(raw_ver)
                        if isinstance(raw_ver, int) and not isinstance(raw_ver, bool)
                        else None
                    )
                    md5 = raw_item.get("md5") if isinstance(raw_item.get("md5"), str) else None
                    error = (
                        raw_item.get("error") if isinstance(raw_item.get("error"), str) else None
                    )
                    items[str(att_key)] = StateItem(
                        output=output,
                        status=status,
                        version=version,
                        md5=md5,
                        error=error,
                    )
            scopes[str(scope_key)] = ScopeState(last_version=last_version, items=items)
        return cls(scopes=scopes)

    def get_scope(self, scope_key: str) -> ScopeState:
        """Return a copy of the state for ``scope_key``, or a fresh empty ``ScopeState``."""
        existing = self._scopes.get(scope_key)
        if existing is None:
            return ScopeState()
        return ScopeState(
            last_version=existing.last_version,
            items={
                key: StateItem(
                    output=item.output,
                    status=item.status,
                    version=item.version,
                    md5=item.md5,
                    error=item.error,
                )
                for key, item in existing.items.items()
            },
        )

    def set_scope(self, scope_key: str, scope: ScopeState) -> None:
        """Replace stored state for ``scope_key``."""
        self._scopes[scope_key] = scope

    def to_dict(self) -> dict[str, Any]:
        """Serialize the manifest to a JSON-compatible dictionary."""
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "scopes": {
                scope_key: {
                    "last_version": scope.last_version,
                    "items": {
                        att_key: asdict(item) for att_key, item in scope.items.items()
                    },
                }
                for scope_key, scope in self._scopes.items()
            },
        }

    def save(self, path: Path) -> bool:
        """Atomically persist the manifest to ``path``; returns False on I/O failure."""
        tmp_path: Path | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(serialized)
                tmp_file.flush()
            os.replace(tmp_path, path)
            return True
        except OSError as exc:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            logger.warning("Could not save state manifest %s: %s", path, exc)
            return False
