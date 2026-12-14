"""Bounded, read-only discovery and retrieval for HakuSpace core metadata."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import unicodedata
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from tensey.deadline import check_deadline


# Shared K1 wire format. The cross-repository fixtures check both parsers.
READ_BYTES = 1024
HEADER_BYTES = 768
CATALOG_NAME = ".hakuspace-core.json"
CATALOG_BYTES = 65536
MAX_ENTRIES = 256
CATALOG_ID = {"owner": "hakuspace", "version": 1}
SOURCE_PATH = re.compile(r"(?:classic|facade|hikai|lib|shared)/[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,62}\.(?:py|sh)", re.ASCII)
FIELDS = (b"HAKU-DESC", b"HAKU-META", b"HAKU-TAGS")
FIELD = re.compile(rb"^# (HAKU-[A-Z][A-Z0-9-]*):")
CODING = re.compile(rb"^[ \t\f]*#.*?coding[:=][ \t]*[-\w.]+")
COMMENT_OR_BLANK = re.compile(rb"^[ \t\f]*(?:#|\r?$)")
SLUG = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", re.ASCII)
INTERFACE = re.compile(r"[a-z][a-z0-9._-]{0,62}", re.ASCII)
ROLES = {
    "facade": {"command", "adapter"},
    "classic": {"adapter", "controller", "library", "service"},
    "hikai": {"controller", "library", "service"},
    "shared": {"command", "controller", "library", "service"},
    "lib": {"controller", "library"},
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def header_start(lines, python):
    index = int(lines[0].startswith((b"#!", b"\xef\xbb\xbf#!")))
    if python:
        first = lines[0].removeprefix(b"\xef\xbb\xbf")
        if CODING.match(first) and index == 0:
            index = 1
        elif len(lines) > 1 and COMMENT_OR_BLANK.match(first) and CODING.match(lines[1]):
            index = 2
    return index


def metadata_prefix(stream, *, python=False):
    """Stop after the metadata block and the shortest adjacent-field lookahead."""
    prefix = stream.readline(READ_BYTES)
    prefix += stream.readline(READ_BYTES - len(prefix))
    count = header_start(prefix.split(b"\n", 2), python) + 3
    for _ in range(count - 2):
        prefix += stream.readline(READ_BYTES - len(prefix))
    if not prefix.endswith(b"\n") or len(prefix) > HEADER_BYTES:
        return prefix
    for byte in b"# HAKU-":
        char = stream.read(1)
        prefix += char
        if char != bytes((byte,)):
            return prefix
    while len(prefix) < READ_BYTES:
        char = stream.read(1)
        prefix += char
        if not char or not (b"A" <= char <= b"Z" or b"0" <= char <= b"9" or char == b"-"):
            break
    return prefix


def parse_header(prefix, *, python=False, expected_scope=None):
    """Read the version 1 block from a bounded source prefix."""
    prefix = prefix[:READ_BYTES]
    lines = prefix.split(b"\n", 6)
    index = header_start(lines, python)
    if len(lines) <= index + 3:
        raise ValueError("missing or unterminated metadata block within read limit")
    if sum(len(line) + 1 for line in lines[:index + 3]) > HEADER_BYTES:
        raise ValueError(f"metadata preamble exceeds {HEADER_BYTES} bytes")

    values = []
    found = set()
    for offset, expected in enumerate(FIELDS):
        line = lines[index + offset].removesuffix(b"\r")
        if index + offset == 0 and python:
            line = line.removeprefix(b"\xef\xbb\xbf")
        match = FIELD.match(line)
        if match and match[1] in found:
            raise ValueError(f"duplicate metadata field {match[1].decode()}")
        marker = b"# " + expected + b": "
        if not line.startswith(marker):
            raise ValueError(f"expected {expected.decode()} in position {offset + 1} of metadata block")
        values.append(line[len(marker):].decode("utf-8"))
        found.add(expected)

    extra = FIELD.match(lines[index + 3])
    if extra:
        field = extra[1]
        reason = "duplicate" if field in found else "unsupported"
        raise ValueError(f"{reason} metadata field {field.decode()}")
    description, raw_meta, raw_tags = values
    if not 1 <= len(description) <= 180 or description.strip() != description or not description.isprintable():
        raise ValueError("description must contain 1–180 printable characters without outer whitespace")

    meta = json.loads(raw_meta, object_pairs_hook=unique_object)
    required = {"v", "scope", "kind", "domain"}
    if not isinstance(meta, dict) or not required <= meta.keys() or meta.keys() - (required | {"interface"}):
        raise ValueError("metadata must contain v, scope, kind, domain and optional interface")
    if type(meta["v"]) is not int or meta["v"] != 1:
        raise ValueError("unsupported metadata version")
    scope, role, domain = (meta[key] for key in ("scope", "kind", "domain"))
    if not isinstance(scope, str) or scope not in ROLES or (expected_scope is not None and scope != expected_scope):
        raise ValueError(f"invalid scope {scope!r} for source scope {expected_scope!r}")
    if not isinstance(role, str) or role not in ROLES[scope]:
        raise ValueError(f"invalid role {role!r} for scope {scope!r}")
    if not isinstance(domain, str) or len(domain) > 32 or not SLUG.fullmatch(domain):
        raise ValueError("invalid domain slug")
    if "interface" in meta and (not isinstance(meta["interface"], str) or not INTERFACE.fullmatch(meta["interface"])):
        raise ValueError("invalid interface ID")
    tags = raw_tags.split(", ")
    if not 1 <= len(tags) <= 8 or len(set(tags)) != len(tags) or any(
        len(tag) > 32 or not SLUG.fullmatch(tag) for tag in tags
    ):
        raise ValueError("expected one to eight unique tag slugs separated by comma and space")
    return {**meta, "description": description, "tags": tags}



MAX_RESULTS = 8
MAX_QUERY = 2048
MAX_TARGETS = 16
DIGEST = re.compile(r"[a-f0-9]{64}", re.ASCII)
SCRIPT = re.compile(r"(?<![\w./-])[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,62}\.(?:sh|py)(?![\w/-]|\.[\w])")
STOP_WORDS = frozenset(
    "a an and are about does do find for in is list me of on or please script scripts show the this "
    "to what which with haku hakuspace hikai tool tools related domain tag interface "
    "ban cac cho cua co dung gi hay la lenh liet ke nao nhung sau tim va ve voi xem".split()
)
ALIASES = {
    "anh nen": ("wallpaper",),
    "hinh nen": ("wallpaper",),
    "quay man hinh": ("recording",),
    "chup man hinh": ("screenshot",),
    "bang tam": ("clipboard",),
    "thong bao": ("notifications",),
    "am thanh": ("audio",),
    "bo chon": ("picker",),
    "thanh trang thai": ("statusbar",),
    "che do ngu": ("idle",),
    "chuyen man hinh": ("projection",),
    "giao dien": ("appearance",),
    "phong chu": ("typography",),
    "bieu tuong": ("icons",),
    "phim tat": ("shortcuts",),
    "tat may": ("poweroff", "power"),
}


class ProviderError(ValueError):
    """The selected installation cannot be used as a metadata provider."""


@dataclass
class ReadMetrics:
    catalog_opens: int = 0
    catalog_bytes: int = 0
    script_opens: int = 0
    script_bytes: int = 0


@contextmanager
def open_directory(path, *, parent=None):
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    if parent is None:
        path = Path(path)
        fd = os.open(path.anchor, flags)
        try:
            for part in path.parts[1:]:
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
        except BaseException:
            os.close(fd)
            raise
    else:
        fd = os.open(path, flags, dir_fd=parent)
    try:
        st = os.fstat(fd)
        if st.st_uid not in (os.getuid(), 0) or st.st_mode & 0o022:
            raise ProviderError("untrusted_directory")
        yield fd
    finally:
        os.close(fd)


def file_identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def read_regular(directory, name, limit, metrics, *, catalog=False):
    # O_PATH pins and inspects the inode without opening a device or blocking on a FIFO.
    fd = os.open(name, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=directory)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_uid not in (os.getuid(), 0) or before.st_mode & 0o022:
            raise ProviderError("untrusted_file")
        with open(f"/proc/self/fd/{fd}", "rb", buffering=0) as stream:
            data = stream.read(limit) if catalog else metadata_prefix(stream, python=name.endswith(".py"))
        after = os.fstat(fd)
        current = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if file_identity(before) != file_identity(after) or file_identity(after) != file_identity(current):
            raise ProviderError("file_changed")
    finally:
        os.close(fd)
    if catalog:
        metrics.catalog_opens += 1
        metrics.catalog_bytes += len(data)
    else:
        metrics.script_opens += 1
        metrics.script_bytes += len(data)
    return data


def read_catalog(directory, metrics):
    raw = read_regular(directory, CATALOG_NAME, CATALOG_BYTES + 1, metrics, catalog=True)
    if len(raw) > CATALOG_BYTES:
        raise ProviderError("catalog_too_large")
    document = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    if not isinstance(document, dict) or document.get("owner") != "hakuspace":
        raise ProviderError("unverified_catalog")
    if type(document.get("version")) is not int or document["version"] != 1:
        raise ProviderError("unsupported_catalog_version")
    return raw, document


def absolute_path(raw):
    path = Path(raw).expanduser()
    if not path.is_absolute() or ".." in path.parts:
        raise ProviderError("invalid_provider_path")
    return path


def catalog_entries(document, source):
    keys = set(CATALOG_ID)
    if source:
        paths = document.get("paths")
        if set(document) != keys | {"paths"} or not isinstance(paths, list):
            raise ProviderError("invalid_source_catalog")
        entries = [(path, None) for path in paths]
    else:
        mode = document.get("mode")
        mapping = document.get("entries")
        required = keys | {"entries", "mode", "revision"}
        if mode == "symlink":
            required.add("source_root")
        if mode not in ("copy", "symlink") or set(document) != required or not isinstance(mapping, dict):
            raise ProviderError("invalid_deployment_manifest")
        revision = document["revision"]
        if not isinstance(revision, str) or not DIGEST.fullmatch(revision):
            raise ProviderError("invalid_deployment_revision")
        canonical = json.dumps({k: v for k, v in document.items() if k != "revision"},
                               sort_keys=True, separators=(",", ":")).encode("ascii")
        if hashlib.sha256(canonical).hexdigest() != revision:
            raise ProviderError("invalid_deployment_revision")
        if mode == "symlink" and not isinstance(document["source_root"], str):
            raise ProviderError("invalid_source_path")
        entries = list(mapping.items())
    if not 0 < len(entries) <= MAX_ENTRIES:
        raise ProviderError("catalog_entry_limit")
    seen = set()
    for path, digest in entries:
        if not isinstance(path, str) or not SOURCE_PATH.fullmatch(path):
            raise ProviderError("invalid_catalog_path")
        name = path.split("/")[1]
        if name in seen:
            raise ProviderError("ambiguous_catalog")
        seen.add(name)
        if not source and (not isinstance(digest, str) or not DIGEST.fullmatch(digest)):
            raise ProviderError("invalid_entry_digest")
    return sorted(entries)


@dataclass(frozen=True)
class KnowledgeRecord:
    basename: str
    path: str
    description: str
    v: int
    scope: str
    kind: str
    domain: str
    tags: tuple[str, ...]
    interface: str | None
    fingerprint: str

    def fields(self, field: str | None, *, exact: bool) -> dict:
        values = {"basename": self.basename}
        if field in {"description", "scope", "kind", "domain", "tags", "interface"}:
            values[field] = getattr(self, field)
        elif exact:
            values.update(description=self.description, scope=self.scope, kind=self.kind, domain=self.domain,
                          tags=self.tags, interface=self.interface, metadata_version=self.v)
        else:
            values.update(description=self.description, domain=self.domain)
        return values


@dataclass(frozen=True)
class KnowledgeIndex:
    source: str | None = None
    status: str = "provider_absent"
    revision: str | None = None
    records: dict[str, KnowledgeRecord] = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)
    mode: str | None = None

    def search(self, topic: str, *, field: str | None = None, limit: int = MAX_RESULTS) -> dict:
        truncated = len(topic) > MAX_QUERY
        query = topic[:MAX_QUERY].strip().strip("`")
        names = tuple(dict.fromkeys(SCRIPT.findall(query)))
        if len(names) > MAX_TARGETS:
            names, truncated = names[:MAX_TARGETS], True
        result = {"found": False, "status": self.status, "source": self.source, "revision": self.revision,
                  "mode": self.mode,
                  "results": [], "unavailable": {}, "match_count": 0, "ambiguous": False, "truncated": truncated}
        if self.status != "ready":
            return result

        related = bool(re.search(r"\b(related|lien quan|tuong tu)\b", normalized(query)))
        ranked = []
        if names and (not related or len(names) > 1):
            ranked = [(self.records[name], "basename") for name in names if name in self.records]
            result["unavailable"] = {name: self.unavailable.get(name, "unknown_script")
                                     for name in names if name not in self.records}
        elif not related and (exact := [r for r in self.records.values() if r.interface == query]):
            ranked = [(r, "interface") for r in exact]
            result["ambiguous"] = len(ranked) > 1
        else:
            anchor = self.records.get(names[0]) if names else None
            if related and names and anchor is None:
                result["unavailable"] = {names[0]: self.unavailable.get(names[0], "unknown_script")}
            else:
                raw = normalized(query)
                if anchor:
                    raw = normalized(" ".join((anchor.domain, *anchor.tags)))
                terms = set(raw.split()) - STOP_WORDS
                for phrase, translations in ALIASES.items():
                    if f" {phrase} " in f" {raw} ":
                        terms.update(translations)
                scored = []
                for record in self.records.values():
                    if record == anchor:
                        continue
                    if anchor:
                        score = 35 * (anchor.domain == record.domain) + 12 * len(set(anchor.tags) & set(record.tags))
                        how = "related"
                    else:
                        score, how = rank_record(record, raw, terms)
                    if score:
                        scored.append((score, record.basename, record, how))
                scored.sort(key=lambda item: (-item[0], item[1]))
                ranked = [(r, how) for _, _, r, how in scored]
                result["ambiguous"] = (len(scored) > 1 and scored[0][0] == scored[1][0]
                                       and scored[0][3] == "partial_basename")
        result["match_count"] = len(ranked)
        cap = max(1, min(limit, MAX_RESULTS))
        result["truncated"] |= len(ranked) > cap
        for record, match in ranked[:cap]:
            projected = record.fields(field, exact=match in ("basename", "interface"))
            result["results"].append({**projected, "match": match, "path": record.path,
                                      "fingerprint": record.fingerprint})
        result["found"] = bool(ranked)
        result["status"] = ("ambiguous" if result["ambiguous"] else "matched" if ranked else
                            "metadata_unavailable" if any(
                                status != "unknown_script" for status in result["unavailable"].values()
                            ) else "not_found")
        return result


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold().replace("đ", "d"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", text, re.ASCII))


def rank_record(record, query, terms):
    name = normalized(Path(record.basename).stem)
    domain = set(normalized(record.domain).split())
    tags = {t for tag in record.tags for t in normalized(tag).split()}
    description = set(normalized(record.description).split())
    if query and query in name and len(query) >= 3:
        return (100 if query == name else 70), "partial_basename"
    name_hits = len(terms.intersection(name.split()))
    domain_hits = len(terms & domain)
    tag_hits = len(terms & tags)
    desc_hits = len(terms & description)
    score = 12 * name_hits + 7 * domain_hits + 6 * tag_hits + 2 * desc_hits
    how = "name_term" if name_hits else "domain" if domain_hits else "tag" if tag_hits else "description"
    return score, how


def discover(*, source_root=None, bin_dir=None, metrics=None) -> KnowledgeIndex:
    """Take one fresh snapshot. No cache survives a tool request."""
    if metrics is None:
        metrics = ReadMetrics()
    if source_root and bin_dir:
        return KnowledgeIndex(status="ambiguous_provider")
    source = bool(source_root)
    chosen = source_root or bin_dir or os.environ.get("HAKU_BIN_DIR") or Path.home() / ".local/bin"
    provider = "hakuspace_source" if source else "hakuspace_deployment"
    unavailable = {}
    declared = ()
    try:
        root = absolute_path(chosen)
        if source:
            root = root / "src/core"
        with ExitStack() as stack:
            directory = stack.enter_context(open_directory(root))
            raw, document = read_catalog(directory, metrics)
            entries = catalog_entries(document, source)
            declared = tuple(path.split("/")[1] for path, _ in entries)
            mode = "source" if source else document["mode"]
            targets = directory
            expected_root = None
            if mode == "symlink":
                expected_root = absolute_path(document["source_root"])
                if expected_root.parts[-2:] != ("src", "core"):
                    raise ProviderError("invalid_source_path")
                targets = stack.enter_context(open_directory(expected_root))
                _, source_manifest = read_catalog(targets, metrics)
                if [path for path, _ in entries] != [path for path, _ in catalog_entries(source_manifest, True)]:
                    raise ProviderError("conflicting_source_catalog")
            scope_fds = {}
            records = {}
            for logical, digest in entries:
                check_deadline()
                scope, name = logical.split("/")
                try:
                    if mode == "copy":
                        parent = directory
                    else:
                        if scope not in scope_fds:
                            scope_fds[scope] = stack.enter_context(open_directory(scope, parent=targets))
                        parent = scope_fds[scope]
                        if mode == "symlink" and os.readlink(name, dir_fd=directory) != str(expected_root / logical):
                            raise ProviderError("redirected_symlink")
                    prefix = read_regular(parent, name, READ_BYTES, metrics)
                    if mode == "symlink" and os.readlink(name, dir_fd=directory) != str(expected_root / logical):
                        raise ProviderError("redirected_symlink")
                    observed = hashlib.sha256(prefix).hexdigest()
                    header = parse_header(prefix, python=name.endswith(".py"), expected_scope=scope)
                    if digest is not None and digest != observed:
                        raise ProviderError("stale_metadata")
                    records[name] = KnowledgeRecord(
                        name, logical, header["description"], header["v"], scope, header["kind"],
                        header["domain"], tuple(header["tags"]), header.get("interface"), observed,
                    )
                except ProviderError as exc:
                    unavailable[name] = str(exc)
                except UnicodeError:
                    unavailable[name] = "invalid_utf8"
                except FileNotFoundError:
                    unavailable[name] = "missing_file"
                except OSError:
                    unavailable[name] = "unreadable_or_redirected_file"
                except (ValueError, RecursionError) as exc:
                    unavailable[name] = (
                        "unsupported_metadata_version" if str(exc) == "unsupported metadata version" else
                        "missing_metadata" if b"# HAKU-" not in prefix else "invalid_metadata"
                    )
            final, _ = read_catalog(directory, metrics)
            if final != raw:
                raise ProviderError("catalog_changed")
            revision = hashlib.sha256(raw).hexdigest() if source else document["revision"]
            return KnowledgeIndex(provider, "ready", revision, dict(sorted(records.items())), unavailable, mode)
    except FileNotFoundError:
        missing = "provider_missing" if source or bin_dir or declared else "provider_absent"
        return KnowledgeIndex(provider if missing != "provider_absent" else None, missing,
                              unavailable=dict.fromkeys(declared, missing))
    except ProviderError as exc:
        return KnowledgeIndex(provider, str(exc), unavailable=dict.fromkeys(declared, str(exc)))
    except (OSError, ValueError, RecursionError):
        return KnowledgeIndex(provider, "invalid_provider", unavailable=dict.fromkeys(declared, "invalid_provider"))


class HakuSpaceKnowledge:
    """One Agent request owns this lazy snapshot, including the man/help guard."""

    def __init__(self, source_root=None, bin_dir=None):
        self.source_root = source_root
        self.bin_dir = bin_dir
        self._request: ContextVar[list[KnowledgeIndex] | None] = ContextVar("hakuspace_request", default=None)

    @contextmanager
    def request(self):
        token = self._request.set([])
        try:
            yield
        finally:
            self._request.reset(token)

    @property
    def index(self):
        snapshot = self._request.get()
        if snapshot:
            return snapshot[0]
        index = discover(source_root=self.source_root, bin_dir=self.bin_dir)
        if snapshot is not None:
            snapshot.append(index)
        return index

    def known(self, basename):
        index = self.index
        return basename in index.records or basename in index.unavailable

    def blocks_help(self, basename, binary_path):
        if not SCRIPT.fullmatch(basename):
            return False
        index = self.index
        if basename in index.records or basename in index.unavailable:
            return True
        if not binary_path or index.status in {"ready", "provider_absent"}:
            return False
        selected = self.bin_dir or os.environ.get("HAKU_BIN_DIR") or Path.home() / ".local/bin"
        return Path(binary_path).absolute().parent == Path(selected).expanduser().absolute()


SCRIPT_COMMAND = re.compile(r"^(domain|tag|interface)\s*:\s*(\S(?:.*\S)?)$", re.IGNORECASE)
HAKU_CONTEXT = re.compile(r"\b(?:haku\s*space|hikai|hakucfg|hakumenu)\b", re.IGNORECASE)
EXACT_WORDS = frozenset(
    "what is does do describe explain description purpose role kind scope domain tag tags interface id of the about "
    "hakuspace hikai script please show tell me va la lam gi dung de vai tro pham vi mo ta chuc nang cua cho biet "
    "lenh ve thuoc mien nhom giao dien ten ach and".split()
)
PROJECTIONS = {
    "kind": ("role", "kind", "vai tro"),
    "scope": ("scope", "pham vi"),
    "domain": ("domain", "mien"),
    "tags": ("tags", "tag"),
    "interface": ("interface", "giao dien"),
    "description": ("description", "describe", "purpose", "mo ta", "chuc nang"),
}


def script_query(topic):
    """Recognize catalog-oriented prompts while leaving ordinary HakuSpace topics portable."""
    bounded = topic[:MAX_QUERY].strip().strip("?")
    explicit = SCRIPT_COMMAND.fullmatch(bounded)
    names = tuple(dict.fromkeys(SCRIPT.findall(bounded)))
    normalized_topic = normalized(bounded)
    if explicit or names:
        return True
    return bool(HAKU_CONTEXT.search(bounded) and (
        set(normalized_topic.split()) & {
            "scripts", "script", "domain", "lien", "quan", "lenh", "tag", "controller", "controllers", "adapter",
        } or any(f" {phrase} " in f" {normalized_topic} " for phrase in ALIASES)
    ))


def exact_query(topic, index):
    """Only terminally answer requests that the structured metadata can satisfy."""
    if len(topic) > MAX_QUERY or any(c in topic for c in ";|\n\r$<>\\"):
        return False
    explicit = SCRIPT_COMMAND.fullmatch(topic.strip().rstrip("?"))
    if explicit:
        return True
    names = tuple(dict.fromkeys(SCRIPT.findall(topic)))
    if not names:
        return False
    words = set(normalized(SCRIPT.sub(" ", topic)).split())
    if words - EXACT_WORDS:
        return False
    return bool(HAKU_CONTEXT.search(topic) or any(
        name in index.records or name in index.unavailable for name in names
    ))


def lookup(index, topic, *, limit=MAX_RESULTS):
    bounded = topic[:MAX_QUERY].strip().rstrip("?")
    explicit = SCRIPT_COMMAND.fullmatch(bounded)
    query = explicit[2] if explicit else bounded
    if SCRIPT.fullmatch(query.strip("`")):
        field = None
    else:
        wording = f" {normalized(SCRIPT.sub(' ', query))} "
        fields = [field for field, phrases in PROJECTIONS.items()
                  if any(f" {phrase} " in wording for phrase in phrases)]
        field = fields[0] if len(fields) == 1 else None
    if explicit and explicit[1].lower() in {"domain", "tag"}:
        key = explicit[1].lower()
        slug = "-".join(normalized(query).split())
        selected = {
            name: record for name, record in index.records.items()
            if (slug == record.domain if key == "domain" else slug in record.tags)
        }
        result = index.search("", field=field)
        ordered = sorted(selected.values(), key=lambda r: r.basename)
        cap = max(1, min(limit, MAX_RESULTS))
        result.update(found=bool(selected), match_count=len(selected), truncated=len(selected) > cap,
                      status=("matched" if selected else "not_found") if index.status == "ready" else index.status,
                      results=[{**r.fields(field, exact=False), "match": key, "path": r.path,
                                "fingerprint": r.fingerprint} for r in ordered[:cap]])
    else:
        result = index.search(query, field=field, limit=limit)
        if explicit and explicit[1].lower() == "interface" and index.status == "ready":
            matches = [r for name, r in index.records.items() if r.interface == query or name == query]
            if not matches and not result["unavailable"]:
                result.update(found=False, status="not_found", results=[], match_count=0, ambiguous=False)
    result["truncated"] |= len(topic) > MAX_QUERY
    return result


def knowledge_answer(result, *, vietnamese=False):
    """Render verified fields as quoted data, including incompleteness and provenance."""
    lines = []
    for row in result["results"]:
        fields = {k: v for k, v in row.items() if k not in {"basename", "path", "fingerprint", "match", "metadata_version"}}
        parts = [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in fields.items()]
        lines.append(f"{row['basename']} — " + ", ".join(parts))
    for name, reason in result["unavailable"].items():
        lines.append(f"{name} — {reason}")
    if not lines:
        lines.append(("Không tìm được metadata đã xác minh" if vietnamese else "No verified HakuSpace metadata")
                     + f" ({result['status']}).")
    if result["ambiguous"]:
        lines.append("Kết quả không duy nhất." if vietnamese else "The lookup is ambiguous.")
    if result["truncated"]:
        lines.append("Đã giới hạn kết quả." if vietnamese else "Results are truncated.")
    if result["source"]:
        lines.append(("Nguồn" if vietnamese else "Source") + f" {result['source']}.")
    return "\n".join(lines)


def knowledge_observation(result, max_chars):
    """A compact JSON observation, with whole records and an explicit omission marker."""
    data = {key: result[key] for key in ("status", "source", "mode", "match_count", "ambiguous", "truncated")}
    data["results"] = []
    data["unavailable"] = {}
    for name, reason in result["unavailable"].items():
        data["unavailable"][name] = reason
        if len(json.dumps(data, ensure_ascii=False, separators=(",", ":"))) > max_chars:
            del data["unavailable"][name]
            data["truncated"] = True
            break
    for original in result["results"]:
        row = {key: value for key, value in original.items() if key not in {"path", "fingerprint"}}
        data["results"].append(row)
        if len(json.dumps(data, ensure_ascii=False, separators=(",", ":"))) > max_chars:
            data["results"].pop()
            data["truncated"] = True
            break
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
