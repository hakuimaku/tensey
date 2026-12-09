"""Deterministic read-only filesystem and multi-stage duplicate scanner."""

from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PARTIAL_CHUNK_BYTES = 4096
FULL_CHUNK_BYTES = 65536


@dataclass(frozen=True)
class FileEntry:
    """Metadata for a single scanned regular file."""

    path: str
    size_bytes: int
    mtime_epoch: float


@dataclass(frozen=True)
class DuplicateGroup:
    """Group of identical regular files sharing the same full SHA-256 digest."""

    digest: str
    size_bytes: int
    files: list[str]
    wasted_bytes: int


@dataclass(frozen=True)
class CleanupCandidate:
    """Deterministic, read-only cleanup candidate identified by rule."""

    reason: str
    paths: list[str]
    reclaimable_bytes: int


@dataclass(frozen=True)
class ScanReport:
    """Structured deterministic output of a directory scan."""

    root: str
    files_scanned: int
    dirs_scanned: int
    total_bytes: int
    skipped_entries: int
    largest_files: list[FileEntry]
    duplicate_groups: list[DuplicateGroup]
    duplicate_wasted_bytes: int
    top_extensions: dict[str, int]
    cleanup_candidates: list[CleanupCandidate]

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a JSON-serializable dictionary."""
        return {
            "root": self.root,
            "files_scanned": self.files_scanned,
            "dirs_scanned": self.dirs_scanned,
            "total_bytes": self.total_bytes,
            "skipped_entries": self.skipped_entries,
            "largest_files": [asdict(f) for f in self.largest_files],
            "duplicate_groups": [asdict(g) for g in self.duplicate_groups],
            "duplicate_wasted_bytes": self.duplicate_wasted_bytes,
            "top_extensions": self.top_extensions,
            "cleanup_candidates": [asdict(c) for c in self.cleanup_candidates],
        }


def _partial_hash(path: Path, size_bytes: int) -> str:
    """Compute a fast BLAKE2b digest from the head and tail of a file."""
    hasher = hashlib.blake2b(digest_size=16)
    with path.open("rb") as fh:
        hasher.update(fh.read(PARTIAL_CHUNK_BYTES))
        if size_bytes > PARTIAL_CHUNK_BYTES * 2:
            fh.seek(size_bytes - PARTIAL_CHUNK_BYTES)
            hasher.update(fh.read(PARTIAL_CHUNK_BYTES))
    return hasher.hexdigest()


def _full_hash(path: Path) -> str:
    """Compute the full SHA-256 digest of a file in streaming chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(FULL_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def find_duplicates(
    entries: list[FileEntry],
    min_size_bytes: int = 1,
) -> tuple[list[DuplicateGroup], int]:
    """Detect duplicate files using size -> partial hash -> full SHA-256.

    Returns (duplicate_groups_sorted_by_wasted_bytes, skipped_count).
    """
    skipped = 0
    by_size: dict[int, list[FileEntry]] = defaultdict(list)
    for entry in entries:
        if entry.size_bytes >= min_size_bytes:
            by_size[entry.size_bytes].append(entry)

    # Stage 2: partial hash for size buckets with >= 2 files.
    by_partial: dict[tuple[int, str], list[FileEntry]] = defaultdict(list)
    small_candidates: list[list[FileEntry]] = []

    for size_bytes, group in by_size.items():
        if len(group) < 2:
            continue
        if size_bytes <= PARTIAL_CHUNK_BYTES * 2:
            small_candidates.append(group)
            continue
        for entry in group:
            try:
                p_digest = _partial_hash(Path(entry.path), size_bytes)
                by_partial[(size_bytes, p_digest)].append(entry)
            except OSError:
                skipped += 1

    # Stage 3: full SHA-256 only for candidates that still collide.
    candidate_groups = small_candidates + [g for g in by_partial.values() if len(g) >= 2]
    by_full: dict[tuple[int, str], list[str]] = defaultdict(list)

    for group in candidate_groups:
        for entry in group:
            try:
                f_digest = _full_hash(Path(entry.path))
                by_full[(entry.size_bytes, f_digest)].append(entry.path)
            except OSError:
                skipped += 1

    duplicates: list[DuplicateGroup] = []
    for (size_bytes, digest), paths in by_full.items():
        if len(paths) < 2:
            continue
        sorted_paths = sorted(paths)
        wasted = size_bytes * (len(sorted_paths) - 1)
        duplicates.append(
            DuplicateGroup(
                digest=digest,
                size_bytes=size_bytes,
                files=sorted_paths,
                wasted_bytes=wasted,
            )
        )

    duplicates.sort(key=lambda g: (-g.wasted_bytes, g.digest))
    return duplicates, skipped


def scan_directory(
    path: str | Path,
    *,
    top_n: int = 10,
    max_depth: int | None = None,
    duplicates: bool = True,
    exclude_hidden: bool = False,
) -> ScanReport:
    """Scan a directory deterministically without modifying any files."""
    if top_n < 0:
        raise ValueError("top_n must be non-negative")
    if max_depth is not None and max_depth < 0:
        raise ValueError("max_depth must be non-negative")

    root = Path(path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Scan path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Scan path is not a directory: {root}")

    entries: list[FileEntry] = []
    ext_counts: Counter[str] = Counter()
    dirs_scanned = 0
    total_bytes = 0
    skipped_entries = 0

    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current_dir, depth = stack.pop()
        try:
            with os.scandir(current_dir) as it:
                for entry in it:
                    if exclude_hidden and entry.name.startswith("."):
                        continue
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            dirs_scanned += 1
                            if max_depth is None or depth < max_depth:
                                stack.append((Path(entry.path), depth + 1))
                        elif entry.is_file(follow_symlinks=False):
                            stat = entry.stat(follow_symlinks=False)
                            size = stat.st_size
                            total_bytes += size
                            entries.append(
                                FileEntry(
                                    path=entry.path,
                                    size_bytes=size,
                                    mtime_epoch=stat.st_mtime,
                                )
                            )
                            suffix = Path(entry.name).suffix.lower() or "<none>"
                            ext_counts[suffix] += 1
                    except OSError:
                        skipped_entries += 1
        except OSError:
            skipped_entries += 1

    largest = sorted(entries, key=lambda e: (-e.size_bytes, e.path))[:top_n]

    dup_groups: list[DuplicateGroup] = []
    if duplicates:
        all_dups, hash_skipped = find_duplicates(entries)
        skipped_entries += hash_skipped
        total_wasted = sum(g.wasted_bytes for g in all_dups)
        dup_groups = all_dups[:top_n]
    else:
        total_wasted = 0

    top_exts = dict(ext_counts.most_common(top_n))

    cleanup_candidates: list[CleanupCandidate] = [
        CleanupCandidate(
            reason="duplicate_files",
            paths=g.files,
            reclaimable_bytes=g.wasted_bytes,
        )
        for g in dup_groups
    ]
    cache_entries = [
        e
        for e in entries
        if "__pycache__" in Path(e.path).parts or Path(e.path).suffix.lower() in {".pyc", ".pyo"}
    ]
    if cache_entries:
        cleanup_candidates.append(
            CleanupCandidate(
                reason="python_bytecode_cache",
                paths=sorted(e.path for e in cache_entries),
                reclaimable_bytes=sum(e.size_bytes for e in cache_entries),
            )
        )

    return ScanReport(
        root=str(root),
        files_scanned=len(entries),
        dirs_scanned=dirs_scanned,
        total_bytes=total_bytes,
        skipped_entries=skipped_entries,
        largest_files=largest,
        duplicate_groups=dup_groups,
        duplicate_wasted_bytes=total_wasted,
        top_extensions=top_exts,
        cleanup_candidates=cleanup_candidates,
    )
