"""Reusable provider registry and attestation selector for read-only Settings."""

from __future__ import annotations

import hashlib
import io
import os
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from tensey.hakuspace_knowledge import (
    CATALOG_ID, DIGEST, ProviderError, ReadMetrics, absolute_path, catalog_entries,
    metadata_prefix, open_directory, read_catalog, read_regular,
)
from tensey.hakuspace_settings import (
    ATTESTATION, CONTROLLER_PATH, MAX_ATTESTATION, PREFERENCE_SCHEMA, PROVIDER,
    decode_json, read_controller,
)


PROVIDERS_ATTESTATION = ".hakuspace-settings-providers.json"
GENERAL_PROVIDER_NAME = "hakuspace.general.settings"
GENERAL_CONTROLLER_PATH = "shared/setting_ctl.py"
THEME_PROVIDER_NAME = "hakuspace.theme.settings"
THEME_CONTROLLER_PATH = "shared/theme_settings_ctl.py"
WALLPAPER_PROVIDER_NAME = "hakuspace.hikai.wallpaper"
WALLPAPER_CONTROLLER_PATH = "hikai/hikai_wallpaper_settings_ctl.py"
AGENT_PROVIDER_NAME = "hakuspace.hikai.agent"
AGENT_CONTROLLER_PATH = "hikai/hikai_agent_settings_ctl.py"
RUNTIME_PROVIDER_NAME = "hakuspace.hikai.runtime"
RUNTIME_CONTROLLER_PATH = "hikai/hikai_runtime_state_ctl.py"


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    namespace: str
    controller_path: str
    preference_schema: int
    availability: dict = field(hash=False)
    attestation: str
    bundled_attestation: bool
    storage_key_mode: str
    allow_unbounded_max: bool
    legacy_fallback: bool
    allow_bounded_string: bool = False
    allow_unverified_namespace_deps: bool = False


SHELL_PROVIDER = ProviderSpec(
    name=PROVIDER,
    namespace="shell",
    controller_path=CONTROLLER_PATH,
    preference_schema=PREFERENCE_SCHEMA,
    availability={"status": "supported", "shells": ["hikai"], "compositors": ["hyprland", "niri", "mango"]},
    attestation=ATTESTATION,
    bundled_attestation=False,
    storage_key_mode="relative",
    allow_unbounded_max=False,
    legacy_fallback=True,
)

GENERAL_PROVIDER = ProviderSpec(
    name=GENERAL_PROVIDER_NAME,
    namespace="general",
    controller_path=GENERAL_CONTROLLER_PATH,
    preference_schema=1,
    availability={"status": "supported", "shells": ["hikai", "classic"], "compositors": ["hyprland", "niri", "mango"]},
    attestation=PROVIDERS_ATTESTATION,
    bundled_attestation=True,
    storage_key_mode="catalog_id",
    allow_unbounded_max=True,
    legacy_fallback=False,
)

THEME_PROVIDER = ProviderSpec(
    name=THEME_PROVIDER_NAME,
    namespace="theme",
    controller_path=THEME_CONTROLLER_PATH,
    preference_schema=1,
    availability={"status": "supported", "shells": ["hikai", "classic"], "compositors": ["hyprland", "niri", "mango"]},
    attestation=PROVIDERS_ATTESTATION,
    bundled_attestation=True,
    storage_key_mode="upper_env",
    allow_unbounded_max=True,
    legacy_fallback=False,
    allow_bounded_string=True,
)

WALLPAPER_PROVIDER = ProviderSpec(
    name=WALLPAPER_PROVIDER_NAME,
    namespace="wallpaper",
    controller_path=WALLPAPER_CONTROLLER_PATH,
    preference_schema=1,
    availability={"status": "supported", "shells": ["hikai"], "compositors": ["hyprland", "niri", "mango"]},
    attestation=PROVIDERS_ATTESTATION,
    bundled_attestation=True,
    storage_key_mode="relative",
    allow_unbounded_max=False,
    legacy_fallback=False,
    allow_bounded_string=False,
)

AGENT_PROVIDER = ProviderSpec(
    name=AGENT_PROVIDER_NAME,
    namespace="agent",
    controller_path=AGENT_CONTROLLER_PATH,
    preference_schema=1,
    availability={"status": "supported", "shells": ["hikai"], "compositors": ["hyprland", "niri", "mango"]},
    attestation=PROVIDERS_ATTESTATION,
    bundled_attestation=True,
    storage_key_mode="upper_env",
    allow_unbounded_max=False,
    legacy_fallback=False,
    allow_bounded_string=True,
)

RUNTIME_PROVIDER = ProviderSpec(
    name=RUNTIME_PROVIDER_NAME,
    namespace="runtime",
    controller_path=RUNTIME_CONTROLLER_PATH,
    preference_schema=1,
    availability={"status": "supported", "shells": ["hikai"], "compositors": ["hyprland", "niri", "mango"]},
    attestation=PROVIDERS_ATTESTATION,
    bundled_attestation=True,
    storage_key_mode="state_file",
    allow_unbounded_max=False,
    legacy_fallback=False,
    allow_bounded_string=False,
    allow_unverified_namespace_deps=True,
)

NON_SHELL_PROVIDERS = (GENERAL_PROVIDER, THEME_PROVIDER, WALLPAPER_PROVIDER, AGENT_PROVIDER, RUNTIME_PROVIDER)
PROVIDERS_BY_NAMESPACE = {
    SHELL_PROVIDER.namespace: SHELL_PROVIDER,
    GENERAL_PROVIDER.namespace: GENERAL_PROVIDER,
    THEME_PROVIDER.namespace: THEME_PROVIDER,
    WALLPAPER_PROVIDER.namespace: WALLPAPER_PROVIDER,
    AGENT_PROVIDER.namespace: AGENT_PROVIDER,
    RUNTIME_PROVIDER.namespace: RUNTIME_PROVIDER,
}


def provider_for_id(setting_id):
    namespace = setting_id.partition(".")[0]
    return PROVIDERS_BY_NAMESPACE.get(namespace)


def provider_for_prefix(prefix):
    if prefix is None:
        return None
    namespace = prefix.partition(".")[0]
    return PROVIDERS_BY_NAMESPACE.get(namespace)


def read_provider_attestation(directory, spec, metrics, revision=None):
    raw = read_regular(directory, spec.attestation, MAX_ATTESTATION + 1, metrics, catalog=True)
    if len(raw) > MAX_ATTESTATION:
        raise ProviderError("invalid_attestation")
    document = decode_json(raw)
    if type(document) is not dict:
        raise ProviderError("invalid_attestation")
    if not spec.bundled_attestation:
        expected = {**CATALOG_ID, "provider": spec.name}
        if revision is not None:
            expected["revision"] = revision
        if (document.keys() != expected.keys() | {"sha256"}
                or type(document.get("version")) is not int
                or any(document.get(key) != value for key, value in expected.items())):
            raise ProviderError("invalid_attestation")
        digest = document["sha256"]
    else:
        expected_keys = {"owner", "version", "providers"} | ({"revision"} if revision is not None else set())
        if (document.keys() != expected_keys
                or document.get("owner") != CATALOG_ID["owner"]
                or type(document.get("version")) is not int
                or document.get("version") != CATALOG_ID["version"]
                or (revision is not None and document.get("revision") != revision)):
            raise ProviderError("invalid_attestation")
        providers = document.get("providers")
        if type(providers) is not dict:
            raise ProviderError("invalid_attestation")
        if spec.name not in providers:
            raise ProviderError("provider_unattested")
        entry = providers[spec.name]
        if (type(entry) is not dict or entry.keys() != {"controller", "sha256"}
                or entry.get("controller") != spec.controller_path):
            raise ProviderError("invalid_attestation")
        digest = entry["sha256"]
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        raise ProviderError("invalid_attestation")
    return digest


def select_provider_controller(spec, source_root, bin_dir):
    """Validate deployment identity and full content for a registered Settings provider."""
    if source_root and bin_dir:
        raise ProviderError("ambiguous_provider")
    source = bool(source_root)
    root = absolute_path(source_root or bin_dir or os.environ.get("HAKU_BIN_DIR") or Path.home() / ".local/bin")
    if source:
        root = root / "src/core"
    metrics = ReadMetrics()
    scope_dir, filename = spec.controller_path.split("/", 1)
    with ExitStack() as stack:
        try:
            directory = stack.enter_context(open_directory(root))
            _, catalog = read_catalog(directory, metrics)
        except FileNotFoundError:
            raise ProviderError("provider_missing" if source or bin_dir or os.environ.get("HAKU_BIN_DIR")
                                else "provider_absent") from None
        entries = dict(catalog_entries(catalog, source))
        mode = "source" if source else catalog["mode"]
        try:
            expected = read_provider_attestation(directory, spec, metrics, None if source else catalog["revision"])
        except FileNotFoundError:
            raise ProviderError("provider_unattested") from None
        if spec.controller_path not in entries:
            raise ProviderError("controller_not_cataloged")
        parent = directory
        if mode == "symlink":
            target = absolute_path(catalog["source_root"])
            if target.parts[-2:] != ("src", "core") or os.readlink(filename, dir_fd=directory) != str(target / spec.controller_path):
                raise ProviderError("redirected_controller")
            parent = stack.enter_context(open_directory(target))
            _, original = read_catalog(parent, metrics)
            if set(dict(catalog_entries(original, True))) != set(entries):
                raise ProviderError("conflicting_source_catalog")
            if read_provider_attestation(parent, spec, metrics) != expected:
                raise ProviderError("conflicting_controller_attestation")
        if mode != "copy":
            parent = stack.enter_context(open_directory(scope_dir, parent=parent))
        controller = read_controller(parent, filename)
        if hashlib.sha256(controller).hexdigest() != expected:
            raise ProviderError("controller_digest_mismatch")
        if not source:
            prefix = metadata_prefix(io.BytesIO(controller), python=True)
            if hashlib.sha256(prefix).hexdigest() != entries[spec.controller_path]:
                raise ProviderError("controller_prefix_mismatch")
        return controller, mode
