"""Utilities for interacting with the Zotero Web API via PyZotero."""

from __future__ import annotations

import re
import time
from contextlib import AbstractContextManager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence, TypeVar

from pyzotero import zotero as zotero_api
from pyzotero.zotero import Zotero as ZoteroAPI  # re-exported type

from .models import AttachmentMetadata
from .settings import ExportSettings
from .utils import get_logger

logger = get_logger()
_citation_key_pattern = re.compile(
    r"^\s*(?:citation\s*key|citationkey|citekey)\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)
_RETRYABLE_STATUS_RE = re.compile(r"\b(?:429|5\d\d)\b")
PARENT_BATCH_SIZE = 50
_NON_PARENT_ITEM_TYPES = frozenset({"attachment", "note", "annotation"})

_T = TypeVar("_T")


def _build_error_tuples() -> tuple[tuple[type[BaseException], ...], tuple[type[BaseException], ...], tuple[type[BaseException], ...]]:
    always_retry: list[type[BaseException]] = [ConnectionError, TimeoutError]
    http_errors: list[type[BaseException]] = []
    never_retry: list[type[BaseException]] = [ValueError, TypeError]

    try:
        from pyzotero import errors as pz_errors

        for name in (
            "TooManyRequestsError",
            "TooManyRetriesError",
            "CouldNotReachURLError",
        ):
            cls = getattr(pz_errors, name, None)
            if isinstance(cls, type) and issubclass(cls, BaseException):
                always_retry.append(cls)
        http_cls = getattr(pz_errors, "HTTPError", None)
        if isinstance(http_cls, type) and issubclass(http_cls, BaseException):
            http_errors.append(http_cls)
        for name in (
            "ResourceNotFoundError",
            "FileDoesNotExistError",
            "UserNotAuthorisedError",
            "InvalidItemFieldsError",
            "MissingCredentialsError",
            "ParamNotPassedError",
            "UnsupportedParamsError",
        ):
            cls = getattr(pz_errors, name, None)
            if isinstance(cls, type) and issubclass(cls, BaseException):
                never_retry.append(cls)
    except Exception:
        pass

    try:
        import httpx

        for name in ("TimeoutException", "NetworkError"):
            cls = getattr(httpx, name, None)
            if isinstance(cls, type) and issubclass(cls, BaseException):
                always_retry.append(cls)
    except Exception:
        pass

    return tuple(always_retry), tuple(http_errors), tuple(never_retry)


_ALWAYS_RETRY_ERRORS, _HTTP_ERRORS, _NEVER_RETRY_ERRORS = _build_error_tuples()


def is_transient_api_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a transient Zotero/network error worth retrying."""
    if isinstance(exc, _NEVER_RETRY_ERRORS):
        return False
    if isinstance(exc, _ALWAYS_RETRY_ERRORS):
        return True
    if _HTTP_ERRORS and isinstance(exc, _HTTP_ERRORS):
        status_code = getattr(exc, "status_code", None)
        if status_code is None:
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int):
            return status_code == 429 or 500 <= status_code < 600
        return bool(_RETRYABLE_STATUS_RE.search(str(exc)))
    return False


def call_with_retry(
    fn: Callable[[], _T],
    *,
    retries: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> _T:
    """Invoke ``fn`` with exponential backoff on transient Zotero/network errors."""
    attempts = max(0, retries) + 1
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if attempt >= attempts - 1 or not is_transient_api_error(exc):
                raise
            delay = min(max_delay, base_delay * (2**attempt))
            logger.debug(
                "Transient Zotero API error (%s: %s); retrying in %.2fs (%d/%d).",
                type(exc).__name__,
                exc,
                delay,
                attempt + 1,
                retries,
            )
            sleep_fn(delay)
    raise RuntimeError("Unreachable retry loop termination")  # pragma: no cover


def _chunked(values: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for idx in range(0, len(values), size):
        yield values[idx : idx + size]


def _normalize_mime_set(values: Iterable[str] | None) -> set[str]:
    if not values:
        return set()
    return {str(v).strip().lower() for v in values if str(v).strip()}


def _normalize_ext_set(values: Iterable[str] | None) -> set[str]:
    if not values:
        return set()
    normalized: set[str] = set()
    for raw in values:
        ext = str(raw).strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = f".{ext}"
        if len(ext) > 1:
            normalized.add(ext)
    return normalized


class ZoteroClient(AbstractContextManager["ZoteroClient"]):
    """Provide read-only access to a Zotero library via the Web API."""

    def __init__(
        self,
        settings: ExportSettings,
        *,
        parent_cache: dict[str, dict] | None = None,
    ) -> None:
        self.settings = settings
        self._client = ZoteroAPI(
            library_id=settings.library_id,
            library_type=settings.library_type,
            api_key=settings.api_key,
        )
        self._collection_filter_keys = set(settings.collections)
        self._tag_filters = {tag.lower() for tag in settings.tags}
        self._parent_cache: dict[str, dict] = {} if parent_cache is None else parent_cache
        self.last_modified_version: int | None = None
        self.filtered_out_count: int = 0

        logger.debug(
            "Initialised ZoteroClient for %s library %s",
            settings.library_type,
            settings.library_id,
        )

    # --- context manager protocol -------------------------------------------------
    def __enter__(self) -> "ZoteroClient":
        return self

    def __exit__(self, exc_type, exc, exc_tb) -> None:
        # PyZotero uses HTTP sessions; nothing explicit to close.
        logger.debug("Closing ZoteroClient")

    # --- public API ---------------------------------------------------------------
    def iter_attachments(
        self,
        *,
        content_types: Iterable[str] | None = None,
        allowed_extensions: Iterable[str] | None = None,
        excluded_extensions: Iterable[str] | None = None,
        since: int | None = None,
        apply_limit: bool = True,
    ) -> Iterator[AttachmentMetadata]:
        """Yield file attachments that satisfy configured filters.

        Uses bulk collection fetches (parents + attachments together) and batched
        ``itemKey`` lookups (up to 50 keys per request) to avoid N+1 API calls.
        """
        yielded = 0
        seen_keys: set[str] = set()
        self.filtered_out_count = 0

        content_type_filter = (
            set(self.settings.content_types)
            if content_types is None
            else _normalize_mime_set(content_types)
        )
        allowed_ext_filter = (
            set(self.settings.allowed_extensions)
            if allowed_extensions is None
            else _normalize_ext_set(allowed_extensions)
        )
        excluded_ext_filter = (
            set(self.settings.excluded_extensions)
            if excluded_extensions is None
            else _normalize_ext_set(excluded_extensions)
        )

        collections_to_fetch: Iterable[str | None]
        if self._collection_filter_keys:
            collections_to_fetch = sorted(self._collection_filter_keys)
        else:
            collections_to_fetch = (None,)

        for collection_key in collections_to_fetch:
            if collection_key is not None:
                items = self._iter_collection_attachments(
                    collection_key=collection_key,
                    seen_keys=seen_keys,
                    content_type_filter=content_type_filter,
                    allowed_ext_filter=allowed_ext_filter,
                    excluded_ext_filter=excluded_ext_filter,
                    since=since,
                )
            else:
                items = self._iter_library_attachments(
                    seen_keys=seen_keys,
                    content_type_filter=content_type_filter,
                    allowed_ext_filter=allowed_ext_filter,
                    excluded_ext_filter=excluded_ext_filter,
                    since=since,
                )

            for metadata in items:
                yield metadata
                yielded += 1
                if apply_limit and self.settings.limit and yielded >= self.settings.limit:
                    return

        if yielded == 0:
            logger.debug("No attachments matched the specified filters.")

    def fetch_attachments_by_keys(
        self,
        attachment_keys: Sequence[str],
        *,
        content_types: Iterable[str] | None = None,
        allowed_extensions: Iterable[str] | None = None,
        excluded_extensions: Iterable[str] | None = None,
    ) -> list[AttachmentMetadata]:
        """Batch-fetch specific attachment keys and their parent metadata."""
        unique_keys = list(dict.fromkeys(k.strip() for k in attachment_keys if k and k.strip()))
        if not unique_keys:
            return []

        content_type_filter = (
            set(self.settings.content_types)
            if content_types is None
            else _normalize_mime_set(content_types)
        )
        allowed_ext_filter = (
            set(self.settings.allowed_extensions)
            if allowed_extensions is None
            else _normalize_ext_set(allowed_extensions)
        )
        excluded_ext_filter = (
            set(self.settings.excluded_extensions)
            if excluded_extensions is None
            else _normalize_ext_set(excluded_extensions)
        )

        raw_attachments: list[dict] = []
        for chunk in _chunked(unique_keys, PARENT_BATCH_SIZE):
            batch = self._fetch_items_by_keys(chunk)
            for item in batch:
                data = item.get("data", {})
                if data.get("itemType") not in (None, "attachment"):
                    continue
                if not self._is_downloadable_attachment(data):
                    continue
                if not self._matches_file_filters(
                    data,
                    content_type_filter=content_type_filter,
                    allowed_ext_filter=allowed_ext_filter,
                    excluded_ext_filter=excluded_ext_filter,
                ):
                    self.filtered_out_count += 1
                    continue
                raw_attachments.append(item)

        parent_keys = [
            item.get("data", {}).get("parentItem")
            for item in raw_attachments
            if item.get("data", {}).get("parentItem")
        ]
        if parent_keys:
            self._fetch_parents_batch(parent_keys)

        metadata_list: list[AttachmentMetadata] = []
        for item in raw_attachments:
            metadata = self._build_metadata(item)
            if metadata is not None:
                metadata_list.append(metadata)
        return metadata_list

    # --- internal helpers ---------------------------------------------------------

    def _iter_collection_attachments(
        self,
        *,
        collection_key: str,
        seen_keys: set[str],
        content_type_filter: set[str],
        allowed_ext_filter: set[str],
        excluded_ext_filter: set[str],
        since: int | None,
    ) -> Iterator[AttachmentMetadata]:
        start = 0
        raw_attachments: list[dict] = []
        while True:
            params: dict[str, Any] = {
                "format": "json",
                "limit": self.settings.chunk_size,
                "start": start,
                "sort": "dateModified",
                "direction": "desc",
            }
            if since is not None:
                params["since"] = since

            batch = call_with_retry(
                lambda ck=collection_key, p=params: self._client.collection_items(ck, **p),
                retries=self.settings.api_retries,
            )
            self._capture_library_version()
            if not batch:
                break

            for item in batch:
                data = item.get("data", {})
                key = data.get("key") or item.get("key")
                if not key:
                    continue
                item_type = data.get("itemType")
                if item_type and item_type != "attachment":
                    if item_type not in _NON_PARENT_ITEM_TYPES:
                        self._parent_cache[key] = item
                    continue
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                if not self._is_downloadable_attachment(data):
                    continue
                if not self._matches_file_filters(
                    data,
                    content_type_filter=content_type_filter,
                    allowed_ext_filter=allowed_ext_filter,
                    excluded_ext_filter=excluded_ext_filter,
                ):
                    self.filtered_out_count += 1
                    continue
                raw_attachments.append(item)

            start += len(batch)
            if self._reached_end_of_pages(start):
                break

        missing_parents = [
            item.get("data", {}).get("parentItem")
            for item in raw_attachments
            if item.get("data", {}).get("parentItem")
            and item.get("data", {}).get("parentItem") not in self._parent_cache
        ]
        if missing_parents:
            self._fetch_parents_batch(missing_parents)

        for item in raw_attachments:
            metadata = self._build_metadata(item)
            if metadata is not None:
                yield metadata

    def _iter_library_attachments(
        self,
        *,
        seen_keys: set[str],
        content_type_filter: set[str],
        allowed_ext_filter: set[str],
        excluded_ext_filter: set[str],
        since: int | None,
    ) -> Iterator[AttachmentMetadata]:
        start = 0
        while True:
            params: dict[str, Any] = {
                "itemType": "attachment",
                "format": "json",
                "limit": self.settings.chunk_size,
                "start": start,
                "sort": "dateModified",
                "direction": "desc",
            }
            if since is not None:
                params["since"] = since

            batch = call_with_retry(
                lambda p=params: self._client.items(**p),
                retries=self.settings.api_retries,
            )
            self._capture_library_version()
            if not batch:
                break

            page_attachments: list[dict] = []
            for item in batch:
                data = item.get("data", {})
                key = data.get("key") or item.get("key")
                if not key or key in seen_keys:
                    continue
                seen_keys.add(key)

                if not self._is_downloadable_attachment(data):
                    continue
                if not self._matches_file_filters(
                    data,
                    content_type_filter=content_type_filter,
                    allowed_ext_filter=allowed_ext_filter,
                    excluded_ext_filter=excluded_ext_filter,
                ):
                    self.filtered_out_count += 1
                    continue
                page_attachments.append(item)

            missing_parents = [
                item.get("data", {}).get("parentItem")
                for item in page_attachments
                if item.get("data", {}).get("parentItem")
                and item.get("data", {}).get("parentItem") not in self._parent_cache
            ]
            if missing_parents:
                self._fetch_parents_batch(missing_parents)

            for item in page_attachments:
                metadata = self._build_metadata(item)
                if metadata is not None:
                    yield metadata

            start += len(batch)
            if self._reached_end_of_pages(start):
                break

    def _capture_library_version(self) -> None:
        request = getattr(self._client, "request", None)
        headers = getattr(request, "headers", None)
        if not headers:
            return
        raw = None
        for key, value in headers.items():
            if str(key).lower() == "last-modified-version":
                raw = value
                break
        if raw is None:
            return
        try:
            version = int(raw)
        except (TypeError, ValueError):
            return
        if self.last_modified_version is None or version > self.last_modified_version:
            self.last_modified_version = version

    def _reached_end_of_pages(self, fetched_so_far: int) -> bool:
        request = getattr(self._client, "request", None)
        headers = getattr(request, "headers", None)
        if not headers:
            return False
        raw = None
        for key, value in headers.items():
            if str(key).lower() == "total-results":
                raw = value
                break
        if raw is None:
            return False
        try:
            total = int(raw)
        except (TypeError, ValueError):
            return False
        return fetched_so_far >= total

    def _fetch_items_by_keys(self, keys: Sequence[str]) -> list[dict]:
        key_param = ",".join(keys)
        batch = call_with_retry(
            lambda kp=key_param, lim=len(keys): self._client.items(
                itemKey=kp, format="json", limit=lim
            ),
            retries=self.settings.api_retries,
        )
        self._capture_library_version()
        return list(batch or ())

    def _fetch_parents_batch(self, parent_keys: Sequence[str]) -> None:
        missing = list(
            dict.fromkeys(
                key for key in parent_keys if key and key not in self._parent_cache
            )
        )
        if not missing:
            return

        for chunk in _chunked(missing, PARENT_BATCH_SIZE):
            try:
                batch = self._fetch_items_by_keys(chunk)
            except TypeError:
                # Fallback for simple test mocks whose items() lacks itemKey support.
                for key in chunk:
                    self._fetch_parent(key)
                continue

            returned_keys: set[str] = set()
            for item in batch:
                key = item.get("data", {}).get("key") or item.get("key")
                if key:
                    self._parent_cache[key] = item
                    returned_keys.add(key)

            for key in chunk:
                if key not in returned_keys:
                    logger.debug(
                        "Parent item %s not found; continuing without metadata", key
                    )
                    self._parent_cache[key] = {}

    def _build_metadata(self, item: dict) -> AttachmentMetadata | None:
        data = item.get("data", {})
        parent_key = data.get("parentItem")
        parent = self._parent_cache.get(parent_key, {}) if parent_key else None

        attachment_collection_keys = tuple(data.get("collections") or ())
        parent_collection_keys = (
            tuple(parent.get("data", {}).get("collections") or ())
            if parent
            else ()
        )
        all_collections = tuple(
            sorted(set(attachment_collection_keys) | set(parent_collection_keys))
        )

        attachment_tags = self._extract_tags(data.get("tags", ()))
        parent_tags = (
            self._extract_tags(parent.get("data", {}).get("tags", ()))
            if parent
            else ()
        )
        all_tags = tuple(sorted(set(attachment_tags + parent_tags)))

        if self._collection_filter_keys and not self._match_collections(
            data.get("collections") or [],
            parent.get("data", {}).get("collections") or [] if parent else [],
        ):
            return None

        if self._tag_filters and not self._match_tags(all_tags):
            return None

        raw_version = data.get("version")
        if raw_version is None:
            raw_version = item.get("version")
        version = (
            int(raw_version)
            if isinstance(raw_version, int) and not isinstance(raw_version, bool)
            else None
        )

        content_type = data.get("contentType")
        md5 = data.get("md5")

        return AttachmentMetadata(
            attachment_key=data["key"],
            parent_item_key=parent_key,
            title=data.get("title"),
            parent_title=parent.get("data", {}).get("title") if parent else None,
            parent_citation_key=self._extract_parent_citation_key(parent)
            if parent
            else None,
            filename=data.get("filename"),
            collections=all_collections,
            tags=all_tags,
            date_added=self._parse_timestamp(data.get("dateAdded")),
            date_modified=self._parse_timestamp(data.get("dateModified")),
            content_type=str(content_type) if content_type else None,
            md5=str(md5) if md5 else None,
            version=version,
        )

    @staticmethod
    def _matches_file_filters(
        data: dict,
        *,
        content_type_filter: set[str],
        allowed_ext_filter: set[str],
        excluded_ext_filter: set[str],
    ) -> bool:
        if content_type_filter:
            content_type = (data.get("contentType") or "").strip().lower()
            if content_type not in content_type_filter:
                return False

        filename = data.get("filename") or ""
        ext = Path(filename).suffix.lower() if filename else ""

        if allowed_ext_filter:
            if ext not in allowed_ext_filter:
                return False
        elif excluded_ext_filter and ext and ext in excluded_ext_filter:
            return False

        return True

    def _match_collections(
        self,
        attachment_keys: Iterable[str],
        parent_keys: Iterable[str],
    ) -> bool:
        if not self._collection_filter_keys:
            return True
        all_keys = set(attachment_keys) | set(parent_keys)
        return bool(all_keys & self._collection_filter_keys)

    def _extract_tags(self, tags: Iterable[dict]) -> tuple[str, ...]:
        names = []
        for tag in tags or []:
            name = tag.get("tag")
            if name:
                names.append(name)
        return tuple(sorted(set(names)))

    def _match_tags(self, names: Iterable[str]) -> bool:
        if not self._tag_filters:
            return True
        lower = {name.lower() for name in names}
        return bool(lower & self._tag_filters)

    def _fetch_parent(self, parent_key: str | None) -> dict:
        if parent_key is None:
            return {}
        if parent_key not in self._parent_cache:
            try:
                self._parent_cache[parent_key] = call_with_retry(
                    lambda pk=parent_key: self._client.item(pk, format="json"),
                    retries=self.settings.api_retries,
                )
            except zotero_api.ResourceNotFound:
                logger.warning(
                    "Parent item %s not found; continuing without metadata", parent_key
                )
                self._parent_cache[parent_key] = {}
        return self._parent_cache[parent_key]

    @staticmethod
    def _extract_parent_citation_key(parent: dict) -> str | None:
        data = parent.get("data", {}) if parent else {}

        direct_key = data.get("citationKey")
        if isinstance(direct_key, str):
            cleaned = direct_key.strip()
            if cleaned:
                return cleaned

        extra = data.get("extra")
        if not isinstance(extra, str):
            return None

        for line in extra.splitlines():
            match = _citation_key_pattern.match(line)
            if match:
                key = match.group(1).strip()
                if key:
                    return key

        return None

    @staticmethod
    def _is_downloadable_attachment(data: dict) -> bool:
        if not data:
            return False

        link_mode = data.get("linkMode")
        if link_mode not in {"imported_file", "imported_url"}:
            logger.debug(
                "Skipping non-imported attachment %s with linkMode=%s",
                data.get("key"),
                link_mode,
            )
            return False

        if not data.get("key"):
            return False

        return True

    @staticmethod
    def _parse_timestamp(value: str | None) -> datetime | None:
        if not value:
            return None
        value = value.strip()
        if value.endswith("Z"):
            value = value.replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
