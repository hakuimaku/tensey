"""Generate or check the V6-S3.1 inventory without running provider or UI code."""

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
DOCS = Path("docs/integration/v6")
QML = Path("src/home/.config/quickshell/hakuspace")
CATALOG = QML / "config/SettingsCatalog.js"
COORDINATOR = QML / "services/SettingsCoordinator.qml"
APP_STATE = QML / "services/AppState.qml"
SHELL = Path("src/core/hikai/hikai_settings_ctl.py")
WALLPAPER = Path("src/core/hikai/hikai_wallpaper_settings_ctl.py")
GENERAL = Path("src/core/shared/setting_ctl.py")
GENERAL_TEMPLATE = Path("src/home/hakucfg/setting.sh")
AGENT = Path("src/core/hikai/hikai_agent_ctl.py")
THEME = Path("src/core/lib/haku_theme.sh")
LIMIT = 262_144
WORD = re.compile(r'"(?:[^"\\]|\\.)*"|(?<=[{,])\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*(?=:)')
SETTING_ID = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z][A-Za-z0-9]*){1,4}", re.ASCII)
RUNTIME_IDS = {
    "layout": "runtime.layout.mode", "dockbar": "runtime.dockbar.enabled", "cava": "runtime.cava.enabled",
    "cava-color": "runtime.cava.colorMode", "cava-dynamic": "runtime.cava.dynamicPosition",
    "cava-position": "runtime.cava.position", "cava-height": "runtime.cava.height",
    "idle-keep-awake": "runtime.idle.keepAwake",
}
RUNTIME_FIELDS = {
    "dockbar": "dockbarManualState", "cava": "cavaLayerState", "cava-color": "cavaColorMode",
    "cava-dynamic": "cavaDynamicPosition", "cava-position": "cavaPosition", "cava-height": "cavaHeight",
    "idle-keep-awake": "idleInhibited",
}
COMPOUND = {
    "layout": "Changes Taskbar request and the persisted status edge through layout recovery.",
    "cava-color": "Can change the Cava color state and the existing renderer configuration.",
    "cava-dynamic": "Enabling the mode also synchronizes the persisted output position.",
    "cava-position": "Changes fixed position and disables dynamic mode.",
    "shell.dock.iconSize": "The Shell controller updates pin icon sizes before publishing the Shell document.",
    "agent.repo.repoPath": "Dedicated relocation can move a checkout and change configuration and the CLI wrapper.",
}
RUNTIME_NEXT = {"shell.sound.system", "shell.sound.panels"}
EXECUTABLE = {"REC_COMMAND", "REC_OPTS", "AWWW_OPTS", "agent.env.llamaServer"}
HARDWARE = {"agent.env.minAvailRamMb", "agent.env.maxTempC", "agent.env.threads", "agent.env.gpuLayers",
            "agent.env.fastGpuLayers", "agent.env.balancedGpuLayers", "agent.env.powerGpuLayers"}
IDLE = "Idle or session behavior can affect locking, display power, suspension or inhibitors."
SOURCE_LIMITS = {
    "hakuspace": [CATALOG, COORDINATOR, APP_STATE, SHELL, GENERAL, GENERAL_TEMPLATE, WALLPAPER, AGENT, THEME,
                  QML / "config/Defaults.js", QML / "shell.qml", QML / "services/ShellSettingsStore.qml",
                  QML / "services/SoundEffects.qml", QML / "services/AgentService.qml",
                  QML / "components/agent/AgentSurface.qml", QML / "ipc/SettingsObservationIpc.qml",
                  QML / "ipc/SettingsMutationOwner.qml", Path("src/core/.hakuspace-core.json"),
                  Path("src/core/.hakuspace-settings.json"), Path("src/core/.hakuspace-settings-owner.json"),
                  Path("src/core/hikai/hikai_chrome_state_ctl.py"), Path("src/core/hikai/hakucfg_editor_ctl.py"),
                  Path("src/core/shared/cava_manager.sh"), Path("src/core/shared/idle_inhibit.sh"),
                  Path("src/core/shared/taskbar_ctl.sh"), Path("src/core/shared/pinned_apps_ctl.py"),
                  Path("scripts/core_metadata.py"), Path("scripts/registry.sh"), Path("scripts/doctor.sh")],
    "tensey": [DOCS / "settings-inventory.json", DOCS / "s1-capability-inventory.json",
                Path("tensey/hakuspace_settings.py"), Path("tensey/hakuspace_mutation.py"),
                Path("tensey/hakuspace_intent.py"), Path("tensey/hakuspace_knowledge.py"),
                Path("tensey/protocol.py")],
}


def unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate key {key!r}")
        value[key] = item
    return value


def no_constant(value):
    raise ValueError(f"Non-JSON constant {value}")


def loads(data):
    return json.loads(data, object_pairs_hook=unique, parse_constant=no_constant)


def read(path, limit=LIMIT):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Source exceeds the audit size limit: {path}")
    return data


def js_literal(text):
    return loads(WORD.sub(lambda match: json.dumps(match[1]) if match[1] else match[0], text))


def catalog_literal(source, name, closing):
    opener = "[" if closing == "]" else "{"
    pattern = rf"^var {name} = ({re.escape(opener)}.*?^{re.escape(closing)})"
    matches = list(re.finditer(pattern, source, re.MULTILINE | re.DOTALL))
    if len(matches) != 1:
        raise ValueError(f"Expected one literal declaration for {name}")
    match = matches[0]
    return js_literal(match[1]), source.count("\n", 0, match.start()) + 1


def enumerate_catalog(source):
    """Mirror only the fixed descriptor assembly and map defaults audited at this checkpoint."""
    if not re.search(r"(?m)^var descriptors = runtime\.concat\(preferences, general\)$", source):
        raise ValueError("Unsupported Settings catalog assembly")
    general_defaults, _ = catalog_literal(source, "generalDefaults", "}")
    lines = source.splitlines()
    indexed = {}
    for group in ("runtime", "preferences", "general"):
        items, start = catalog_literal(source, group, "]")
        for offset, raw in enumerate(items, 1):
            item = dict(raw)
            key = item["key"]
            catalog_id = item.get("id", key)
            if catalog_id in indexed or not isinstance(catalog_id, str):
                raise ValueError(f"Duplicate or invalid catalog ID: {catalog_id}")
            if group == "general":
                category = item["category"]
                item["category"] = ({"WELCOME_MSG": "Shell", "NIGHT_LIGHT_TEMPERATURE": "Power & Session",
                                     "SCREENSHOT_DIR": "Capture", "AWWW_OPTS": "Advanced", "REC_OPTS": "Advanced"}
                                    .get(key, {"General": "Look", "Appearance": "Look", "Recording": "Capture",
                                               "Session": "Power & Session"}.get(category, category)))
                item.update(provider=item.get("store", "general"), group="Startup" if key == "WELCOME_MSG" else item["category"],
                            defaultValue=general_defaults[key], effectMode=item.get("restartPolicy", "next-action"),
                            availability={"shell": ["hikai", "classic"], "wm": ["hyprland", "niri", "mango"]},
                            dependsOn=[{"id": "ACCENT_COLOR_BASED_ON_WALLPAPER", "equals": True, "behavior": "disable"}]
                            if key == "ACCENT_COLOR_MODE" else [])
            else:
                item.setdefault("availability", {"shell": ["hikai"], "wm": ["hyprland", "niri", "mango"]})
                item.setdefault("effectMode", "live")
                if group == "runtime":
                    item.update(provider="runtime-state")
                    item.setdefault("category", "Shell")
                    item.setdefault("dependsOn", [{"id": "cava", "equals": True, "behavior": "collapse"}]
                                    if key.startswith("cava") and key != "cava" else [])
            line = start + offset
            if catalog_id not in lines[line - 1]:
                raise ValueError(f"Catalog row layout changed at {catalog_id}")
            indexed[catalog_id] = (item, line)
    return indexed


def static_value(node, known):
    if isinstance(node, ast.Dict):
        result = {}
        for key, value in zip(node.keys, node.values, strict=True):
            v = static_value(value, known)
            if key is None:
                result.update(v)
            else:
                result[ast.literal_eval(key)] = v
        return result
    if isinstance(node, ast.Name) and node.id in known:
        return known[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "dict"
            and node.func.attr == "fromkeys" and len(node.args) == 2 and not node.keywords):
        return dict.fromkeys(*(ast.literal_eval(arg) for arg in node.args))
    return ast.literal_eval(node)


def constants(root, path, names):
    result = {}
    locations = {}
    for node in ast.parse(read(root / path)).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in names:
                result[name] = static_value(node.value, result)
                locations[name] = node.lineno
    if result.keys() != set(names):
        raise ValueError(f"Controller constants missing in {path}: {set(names) - result.keys()}")
    return result, locations


def shell_template(root, path, key):
    lines = read(root / path).decode().splitlines()
    matches = [(i, line.split("=", 1)[1]) for i, line in enumerate(lines, 1) if line.startswith(key + "=")]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one template literal for {key}")
    line, value = matches[0]
    atom = re.fullmatch(r'\s*("(?:[^"\\]|\\.)*"|true|false|[0-9]+|\(\))\s*(?:#.*)?', value)
    if not atom:
        raise ValueError(f"Unsupported template expression for {key}")
    return ([] if atom[1] == "()" else loads(atom[1])), line


def app_state_default(root, prop):
    source = read(root / APP_STATE).decode()
    declaration = re.search(rf"(?m)^\s*(?:readonly )?property \w+ {prop}: (.+)$", source)
    if declaration is None:
        raise ValueError(f"Missing AppState property: {prop}")
    return loads(declaration[1].strip()), source.count("\n", 0, declaration.start(1)) + 1


def stable_id(catalog_id, row, storage_key):
    provider = row["provider"]
    if provider == "shell":
        candidate = "shell." + storage_key
    elif provider == "general":
        first, *rest = storage_key.lower().split("_")
        candidate = "general.settings." + first + "".join(part.capitalize() for part in rest)
    elif provider == "theme":
        candidate = "theme.font." + row["key"]
    else:
        candidate = RUNTIME_IDS.get(catalog_id, catalog_id)
    if not SETTING_ID.fullmatch(candidate) or len(candidate) > 96:
        raise ValueError(f"Invalid stable ID: {candidate}")
    return candidate


def cite(path, symbol, line=None):
    return {"path": path.as_posix(), "symbol": symbol} | ({"line": line} if line else {})


def binding_facts(root):
    shell, shell_lines = constants(root, SHELL, ("DEFAULTS", "CHROME_ALLOWED", "PILOT_LABELS", "RUNTIME_IDS",
                                                  "MUTATION_OPERATIONS", "MAX_SETTING_IDS"))
    wall, wall_lines = constants(root, WALLPAPER, ("DEFAULTS", "CHOICES", "BOUNDS"))
    general, general_lines = constants(root, GENERAL, ("KINDS",))
    agent, agent_lines = constants(root, AGENT, ("DEFAULT_REPO_PATH", "GPU_LAYER_ENV_KEYS", "ENV_DEFAULTS", "ENV_KEY_MAP"))
    return {"shell": (shell, shell_lines), "wallpaper": (wall, wall_lines), "general": (general, general_lines),
            "agent": (agent, agent_lines)}


def default_for(root, provider, catalog_id, row, storage, facts):
    key = row["key"]
    if provider in ("shell", "wallpaper"):
        values, lines = facts[provider]
        path = SHELL if provider == "shell" else WALLPAPER
        return values["DEFAULTS"][row["section"]][key], cite(path, "DEFAULTS", lines["DEFAULTS"])
    if provider == "agent":
        values, lines = facts[provider]
        name = "DEFAULT_REPO_PATH" if key == "repoPath" else "ENV_DEFAULTS"
        if name == "ENV_DEFAULTS" and values["ENV_KEY_MAP"][key] != storage:
            raise ValueError(f"Agent storage mismatch at {catalog_id}")
        return (values[name] if key == "repoPath" else values[name][key]), cite(AGENT, name, lines[name])
    if provider == "general":
        if key not in facts["general"][0]["KINDS"]:
            raise ValueError(f"Missing managed literal for {key}")
        value, line = shell_template(root, GENERAL_TEMPLATE, key)
        return value, cite(GENERAL_TEMPLATE, key, line)
    if provider == "theme":
        name = "THEME_DEFAULT_FONT" if key == "family" else "THEME_DEFAULT_SIZE"
        value, line = shell_template(root, THEME, name)
        return (value if key == "family" else int(value)), cite(THEME, name, line)
    if catalog_id == "layout":
        taskbar, _ = app_state_default(root, "taskbarManualState")
        edge = facts["shell"][0]["DEFAULTS"]["chrome"]["statusEdge"]
        return ("taskbar" if taskbar else {"left": "leftbar", "top": "topbar"}[edge],
                cite(COORDINATOR, "read (derived fallback from AppState and DEFAULTS.chrome.statusEdge)"))
    prop = RUNTIME_FIELDS[catalog_id]
    value, line = app_state_default(root, prop)
    return value, cite(APP_STATE, prop, line)


def source_hashes(haku, tensey):
    result = {}
    for repo, paths in SOURCE_LIMITS.items():
        root = haku if repo == "hakuspace" else tensey
        result[repo] = {path.as_posix(): hashlib.sha256(read(root / path)).hexdigest() for path in sorted(paths)}
    return result


def semantics(catalog_id, provider, default):
    if catalog_id == "layout":
        return "derived_value"
    if provider == "runtime-state":
        return "runtime_only"
    return "list_preference" if type(default) is list else "independent_scalar_preference"


def status_for(catalog_id, provider, semantic, readable, runtime):
    if catalog_id == "wallpaper.browser.showMetadata":
        return "persisted_effect_unverified"
    if provider == "shell":
        if semantic == "list_preference":
            return "deferred_bounded_list_read"
        if readable and runtime:
            return "preserve_pilot_runtime_and_isolated_mutation"
        if readable:
            return "preserve_pilot_and_include_in_v4"
        return "candidate_s3_2_scalar_read"
    if provider in ("general", "theme", "wallpaper"):
        return "defer_to_s3_4_knowledge"
    return "defer_to_s3_5_knowledge"


def constraints_for(old, facts, default):
    provider, storage = old["provider"], old["storage_key"]
    validation = dict(old["validation"])
    if provider == "shell" and storage.startswith("chrome."):
        validation["values"] = list(facts["shell"][0]["CHROME_ALLOWED"][storage.split(".")[1]])
    if provider == "wallpaper":
        key = storage.split(".")[1]
        source = facts["wallpaper"][0]
        if key in source["CHOICES"]:
            validation["values"] = list(source["CHOICES"][key])
        if key in source["BOUNDS"]:
            validation["min"], validation["max"] = source["BOUNDS"][key]
    validation["backend_step"] = validation.get("multiple_of")
    if type(default) is int and provider not in ("runtime-state",) and validation["backend_step"] is None:
        validation["backend_step"] = 1
    return validation


def runtime_details(catalog_id, provider, full_id, old, observed):
    consumers = old.get("consumers", [])
    if provider == "runtime-state":
        consumers = [APP_STATE.as_posix(), COORDINATOR.as_posix()]
    if observed:
        mechanism = "Settings v2 nonce-bound hikaiSettingsObservation.observeV1 with persisted revision and typed sound consumer."
        conditions = "Identified Hikai Wayland instance, qualified Niri evidence, ready sound daemon, canonical correlated preference, clean target and master, idle conflict-free store."
    elif provider == "runtime-state":
        mechanism = "AppState FileView and SettingsCoordinator state; no S3.1 verified observation."
        conditions = "Provider UI availability and dependencies apply; runtime IPC remains unqualified."
    else:
        mechanism = "No qualified runtime observation for this entry."
        conditions = "Catalog availability is a UI condition. The provider cannot certify effective runtime state."
    if full_id in RUNTIME_NEXT:
        mechanism += " S3.3 candidate: extend the typed SoundEffects consumer sample after qualification."
    return {"consumer": consumers, "observation": mechanism, "conditions": conditions, "effect": old["application"]}


def inventory_row(root, catalog_id, item, line, old, providers, facts):
    provider = item["provider"]
    storage = old["storage_key"]
    if provider != old["provider"] or (provider in ("shell", "wallpaper") and storage != f"{item['section']}.{item['key']}"):
        raise ValueError(f"Provider or storage mismatch at {catalog_id}")
    if provider == "general" and storage != item["key"] or provider == "theme" and storage != item["key"]:
        raise ValueError(f"Storage key mismatch at {catalog_id}")
    full_id = stable_id(catalog_id, item, storage)
    verified_reads = facts["shell"][0]["PILOT_LABELS"]
    runtime_ids = facts["shell"][0]["RUNTIME_IDS"]
    read_qualified = full_id in verified_reads
    observed = full_id in runtime_ids
    owners = providers[provider]
    default, provenance = default_for(root, provider, catalog_id, item, storage, facts)
    semantic = semantics(catalog_id, provider, default)
    constraints = constraints_for(old, facts, default)
    declared_type = constraints.get("type", {bool: "boolean", int: "integer", str: "string"}[type(default)]
                                    if type(default) in (bool, int, str) else "array")
    numeric = item["control"] in ("number", "integer", "duration")
    ui = {field: item[field] for field in ("control", "min", "max", "options", "unit", "allowEmpty", "allowUnset",
                                          "nonNegativeInteger", "resettable") if field in item}
    ui["step"] = item.get("step", 1) if numeric else None
    ui["resettable"] = item.get("resettable", True)
    ui["availability"] = item["availability"]
    ui["default"] = item["defaultValue"]
    issues = []
    if default != item["defaultValue"] or type(default) is not type(item["defaultValue"]):
        issues.append("catalog_default_differs_from_authority")
    if numeric:
        for bound, label in (("min", "minimum"), ("max", "maximum")):
            if item.get(bound) != constraints.get(bound):
                if provider != "runtime-state" or bound in constraints:
                    issues.append(f"ui_{label}_differs")
    if numeric and constraints["backend_step"] is not None and ui["step"] != constraints["backend_step"]:
        issues.append("ui_step_differs")
    if item.get("options") and constraints.get("values"):
        if {option["value"] for option in item["options"]} != set(constraints["values"]):
            issues.append("ui_enum_set_differs")
    if catalog_id == "wallpaper.browser.showMetadata":
        issues.append("no_runtime_consumer_found")
    if catalog_id == "shell.topbar.centerPromptList":
        issues.append("list_wire_and_privacy_bounds_deferred")
    if catalog_id == "agent.env.model":
        issues.append("legacy_default_resolves_through_selected_checkout")
    if full_id.startswith("shell.idle.") and full_id.endswith("Timeout"):
        issues.append("cumulative_stage_delay_ui_error_text_misstates_ordering")
    if catalog_id == "EXIT_APP_LIST_USER":
        issues.append("backend_accepts_duplicate_and_whitespace_only_items")
    operation = "compound" if catalog_id in COMPOUND else ("explicit_runtime_action" if provider == "runtime-state" else "preference_assignment")
    risk = "elevated" if full_id == "shell.sound.enabled" else old["future_write_risk"]
    security = ("Executable or argument configuration can change what the desktop runs." if catalog_id in EXECUTABLE
                else "Changes resource limits or inference hardware policy." if catalog_id in HARDWARE
                else IDLE if full_id.startswith(("shell.idle.", "runtime.idle.")) else old["application"])
    persistence = owners["storage"]
    if provider == "theme":
        storage = "FONT_FAMILY" if item["key"] == "family" else "FONT_SIZE"
    elif provider == "agent":
        if item["key"] == "repoPath":
            storage, persistence = "repoPath", "~/hakucfg/hikai/hikai-agent.json"
        else:
            persistence = "${XDG_CONFIG_HOME:-~/.config}/tensey/.env"
    return {
        "catalog_id": catalog_id, "stable_id": full_id, "provider": provider, "storage_key": storage,
        "ui_key": item["key"], "page": item["category"], "group": item["group"], "label": item["label"],
        "controller": old.get("controllers", [owners["controller"]]),
        "authoritative_type": declared_type, "authoritative_default": {"value": default, "provenance": provenance},
        "backend_constraints": constraints, "ui": ui, "dependencies": item.get("dependsOn", []),
        "persistence_location": persistence, "read_interface": old.get("read_interface", owners["read"]),
        "write_interface": old.get("write_interface", owners["write"]),
        "runtime": runtime_details(catalog_id, provider, full_id, old, observed),
        "lifecycle": {"ui_effect_mode": item["effectMode"], "assessment": old["application"]},
        "compound_write": COMPOUND.get(catalog_id), "security_and_resources": security,
        "classification": {"knowledge": "qualified_typed_discovery" if read_qualified else "audited_catalog_only",
                           "authoritative_schema": "controller_contract" if provider != "runtime-state" else "controller_and_state_contract",
                           "value_semantics": semantic, "operation_semantics": operation, "risk": risk},
        "current": {"qualified_preference_read": read_qualified, "qualified_runtime_observation": observed,
                    "qualified_isolated_mutation": observed, "production_mutation_eligible": False},
        "proposed": {"disposition": status_for(catalog_id, provider, semantic, read_qualified, observed),
                     "s3_2_scalar_read": provider == "shell" and semantic == "independent_scalar_preference",
                     "s3_3_runtime_candidate": full_id in RUNTIME_NEXT,
                     "s3_3_isolated_mutation_candidate": full_id in RUNTIME_NEXT},
        "source_evidence": [cite(CATALOG, catalog_id, line), cite(COORDINATOR, "read/set"), provenance],
        "open_questions": issues,
    }


def capability_matrix(rows):
    return [{"catalog_id": row["catalog_id"], "stable_id": row["stable_id"], "provider": row["provider"],
             **row["classification"], "current": row["current"], "proposed": row["proposed"],
             "open_questions": row["open_questions"]} for row in rows]


def build(haku, tensey=ROOT):
    historic = loads(read(tensey / DOCS / "settings-inventory.json"))
    pilot = loads(read(tensey / DOCS / "s1-capability-inventory.json"))
    previous = {row["id"]: row for row in historic["settings"]}
    declarations = enumerate_catalog(read(haku / CATALOG).decode())
    if len(previous) != len(historic["settings"]) or declarations.keys() != previous.keys():
        raise ValueError(f"Catalog requires reconciliation: added {sorted(declarations.keys() - previous.keys())}, "
                         f"removed {sorted(previous.keys() - declarations.keys())}")
    facts = binding_facts(haku)
    rows = [inventory_row(haku, key, *declarations[key], previous[key], historic["providers"], facts) for key in sorted(declarations)]
    ids = {row["stable_id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate stable protocol ID")
    for row in rows:
        for dependency in row["dependencies"]:
            if dependency["id"] not in declarations:
                raise ValueError(f"Unmapped dependency at {row['catalog_id']}: {dependency['id']}")
        for relative in row["controller"]:
            if not (haku / relative).is_file():
                raise ValueError(f"Missing controller: {relative}")
    reads = {row["catalog_id"] for row in rows if row["current"]["qualified_preference_read"]}
    if reads != {row["id"] for row in pilot["settings"] if row["s1_read"]}:
        raise ValueError("Existing qualified reads diverged from the S1 checkpoint")
    haku_runtime = facts["shell"][0]["RUNTIME_IDS"]
    client, _ = constants(tensey, Path("tensey/hakuspace_settings.py"), ("RUNTIME_IDS", "MAX_IDS", "MAX_REQUEST", "MAX_RESPONSE"))
    if client["RUNTIME_IDS"] != haku_runtime:
        raise ValueError("Tensey and HakuSpace runtime allowlists diverged")
    if facts["shell"][0]["MUTATION_OPERATIONS"] != ("preview", "authorize", "commit", "cancel", "status"):
        raise ValueError("Existing Settings v3 mutation operations changed")
    owner = read(haku / QML / "ipc/SettingsMutationOwner.qml").decode()
    deployed_shell = read(haku / QML / "shell.qml").decode()
    if ("property bool qualification: false" not in owner or "property bool legacyFixture: false" not in owner
            or not re.search(r"(?m)^    Ipc.SettingsMutationOwner \{\}$", deployed_shell)):
        raise ValueError("Production owner activation requires a new audit")
    count_core = len(loads(read(haku / "src/core/.hakuspace-core.json"))["paths"])
    summary = {
        "catalog_entries": len(rows), "classified": len(rows), "core_metadata_entries": count_core,
        "providers": dict(Counter(row["provider"] for row in rows)),
        "value_semantics": dict(Counter(row["classification"]["value_semantics"] for row in rows)),
        "operation_semantics": dict(Counter(row["classification"]["operation_semantics"] for row in rows)),
        "risk": dict(Counter(row["classification"]["risk"] for row in rows)),
        "current_reads": len(reads), "current_runtime": len(haku_runtime), "current_isolated_mutations": len(haku_runtime),
        "production_mutations": 0, "rows_with_open_questions": sum(bool(row["open_questions"]) for row in rows),
        "s3_2_scalar_read_total": sum(row["proposed"]["s3_2_scalar_read"] for row in rows),
        "s3_2_new_read_candidates": sum(row["proposed"]["s3_2_scalar_read"] and not row["current"]["qualified_preference_read"] for row in rows),
        "s3_3_isolated_mutation_candidates_by_risk": dict(Counter(row["classification"]["risk"] for row in rows
                                                                 if row["proposed"]["s3_3_isolated_mutation_candidate"])),
    }
    non_catalog = [dict(row) for row in historic["non_catalog_fields"]]
    for row in non_catalog:
        name = row["id"].rsplit(".", 1)[-1]
        section = row["id"].split(".")[1]
        value = facts[row["provider"]][0]["DEFAULTS"][section][name]
        if value != row["default"] or type(value) is not type(row["default"]):
            raise ValueError(f"Changed backend-only default for {row['id']}")
        if name == "centerPromptDuration":
            row["open_question"] = "Controller default is 20 seconds. The pre-load QML fallback is 10 seconds."
            row["source_evidence"] = [cite(SHELL, "DEFAULTS"), cite(QML / "config/Defaults.js", "shellDefaults")]
    inv = {"version": 1, "checkpoint": "V6-S3.1", "summary": summary, "source_sha256": source_hashes(haku, tensey),
           "existing_wire_limits": {"controller_ids": facts["shell"][0]["MAX_SETTING_IDS"], "client_ids": client["MAX_IDS"],
                                    "request_bytes": client["MAX_REQUEST"], "response_bytes": client["MAX_RESPONSE"]},
           "settings": rows, "non_catalog_preferences": non_catalog,
           "retired_values": historic["retired_values"], "non_setting_actions": historic["non_setting_actions"],
           "config_editor_operations": historic["configs"]}
    matrix = {"version": 1, "checkpoint": "V6-S3.1", "summary": summary, "settings": capability_matrix(rows)}
    return inv, matrix


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hakuspace-root", type=Path, required=True)
    parser.add_argument("--tensey-root", type=Path, default=ROOT)
    parser.add_argument("--write", action="store_true", help="Regenerate both Tensey audit snapshots")
    args = parser.parse_args(argv)
    try:
        inventory, matrix = build(args.hakuspace_root.resolve(strict=True), args.tensey_root.resolve(strict=True))
        for suffix, value in (("settings-inventory", inventory), ("capability-matrix", matrix)):
            path = ROOT / DOCS / f"s3.1-{suffix}.json"
            data = encoded(value)
            if args.write:
                path.write_bytes(data)
            elif not path.is_file() or path.read_bytes() != data:
                raise ValueError(f"Audit snapshot differs from checked sources: {path.name}")
    except (OSError, ValueError, KeyError, SyntaxError) as error:
        print(f"S3.1 audit failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(inventory["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
