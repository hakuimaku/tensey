"""V6-P2.1 isolated deployment qualification for HakuSpace copy and symlink modes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evals.benchmark.hakuspace_s1 import NoInference
from tensey.agent import AgentRunner
from tensey.config import load_config
from tensey.hakuspace_v4 import clear_capability_cache, query_agent_settings
from tensey.safety import build_default_registry


SOURCE = Path("/home/hakuimaku/hakuspace")
STALE_BASELINE_COMMIT = "4ef4e1d5b2b355a36eec4a9bc7b6f473c9e90dd3"
RECEIPT_NAMES = (
    ".hakuspace-core.json",
    ".hakuspace-settings.json",
    ".hakuspace-settings-owner.json",
    ".hakuspace-settings-providers.json",
)
SAMPLE_IDS_6_PROVIDERS = (
    "shell.sound.volume",
    "general.settings.nightLightTemperature",
    "theme.font.family",
    "wallpaper.browser.filter",
    "agent.env.model",
    "runtime.cava.enabled",
)


def _deploy_env(home: Path, repo: Path) -> dict[str, str]:
    return {
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "HAKU_DIR": str(repo),
        "PATH": os.environ["PATH"],
        "TERM": "xterm-256color",
    }


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.stdout.strip()


def _run_metadata_check(repo: Path, deployed_bin: Path, mode: str) -> subprocess.CompletedProcess[str]:
    script = (
        f"source {json.dumps(str(repo / 'scripts/variables.sh'))}; "
        f"registry_core_files | {json.dumps(sys.executable)} "
        f"{json.dumps(str(repo / 'scripts/core_metadata.py'))} "
        f"{json.dumps(str(repo / 'src/core'))} --deployed-bin {json.dumps(str(deployed_bin))} "
        f"--deploy-mode {mode}"
    )
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )


class DeploymentQualificationP21Tests(unittest.TestCase):
    def setUp(self):
        clear_capability_cache()

    def _clone_repo(self, area: Path) -> Path:
        repo = area / "hakuspace"
        subprocess.run(
            ["git", "clone", "--quiet", "--no-hardlinks", str(SOURCE), str(repo)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return repo

    def test_reproduce_stale_blocker_and_upgrade_symlink_and_copy(self):
        with TemporaryDirectory(prefix="tensey-p21-upgrade-") as area:
            root = Path(area)
            repo = self._clone_repo(root)
            head_commit = _git(repo, "rev-parse", "HEAD")

            for mode in ("symlink", "copy"):
                clear_capability_cache()
                _git(repo, "checkout", "--quiet", STALE_BASELINE_COMMIT)
                home = root / f"home-{mode}"
                bin_dir = home / ".local/bin"
                env = _deploy_env(home, repo)

                subprocess.run(
                    ["bash", str(repo / "scripts/core.sh"), "--mode", mode],
                    env=env, check=True, capture_output=True, text=True, timeout=30,
                )
                old_check = _run_metadata_check(repo, bin_dir, mode)
                self.assertEqual(old_check.returncode, 0, old_check.stderr)
                self.assertIn("132 scripts", old_check.stdout)

                # Advance source checkout without upgrading deployed bin: reproduce stale P2 blocker.
                _git(repo, "checkout", "--quiet", head_commit)
                if mode == "symlink":
                    self.assertEqual(
                        query_agent_settings("capabilities", complete=True, bin_dir=bin_dir)["status"],
                        "conflicting_source_catalog",
                    )
                    self.assertEqual(
                        query_agent_settings("get", ["general.settings.welcomeMsg"], bin_dir=bin_dir)["status"],
                        "conflicting_source_catalog",
                    )
                    self.assertEqual(
                        query_agent_settings("get", ["theme.font.family"], bin_dir=bin_dir)["status"],
                        "conflicting_source_catalog",
                    )
                else:
                    stale_cap = query_agent_settings("capabilities", complete=True, bin_dir=bin_dir)
                    self.assertEqual(stale_cap["status"], "ok")
                    self.assertEqual(stale_cap["total"], 61)
                for unattested_id in ("wallpaper.browser.filter", "agent.env.model", "runtime.cava.enabled"):
                    self.assertEqual(
                        query_agent_settings("get", [unattested_id], bin_dir=bin_dir)["status"],
                        "provider_unattested",
                    )

                # Upgrade using actual HakuSpace core deployment pipeline.
                subprocess.run(
                    ["bash", str(repo / "scripts/core.sh"), "--mode", mode],
                    env=env, check=True, capture_output=True, text=True, timeout=30,
                )
                clear_capability_cache()
                new_check = _run_metadata_check(repo, bin_dir, mode)
                self.assertEqual(new_check.returncode, 0, new_check.stderr)
                self.assertIn("134 scripts", new_check.stdout)

                receipts = {name: json.loads((bin_dir / name).read_text(encoding="utf-8")) for name in RECEIPT_NAMES}
                rev = receipts[".hakuspace-core.json"]["revision"]
                self.assertEqual(receipts[".hakuspace-core.json"]["mode"], mode)
                self.assertEqual(len(receipts[".hakuspace-core.json"]["entries"]), 134)
                self.assertEqual(receipts[".hakuspace-settings.json"]["revision"], rev)
                self.assertEqual(receipts[".hakuspace-settings-owner.json"]["revision"], rev)
                self.assertEqual(receipts[".hakuspace-settings-owner.json"]["role"], "settings-owner-worker")
                self.assertEqual(receipts[".hakuspace-settings-providers.json"]["revision"], rev)
                self.assertEqual(len(receipts[".hakuspace-settings-providers.json"]["providers"]), 5)

                cap = query_agent_settings("capabilities", complete=True, bin_dir=bin_dir)
                self.assertEqual(cap["status"], "ok")
                self.assertEqual(cap["mode"], mode)
                self.assertEqual(cap["total"], 84)
                self.assertEqual(len(cap["ids"]), 84)
                self.assertEqual(len(cap["providers"]), 6)

                sample = query_agent_settings("get", list(SAMPLE_IDS_6_PROVIDERS), bin_dir=bin_dir)
                self.assertEqual(sample["status"], "ok")
                self.assertEqual([row["id"] for row in sample["settings"]], list(SAMPLE_IDS_6_PROVIDERS))

                cfg = replace(load_config(model="fast", level="low", env_file=Path("/nonexistent")),
                              hakuspace_bin=str(bin_dir))
                self.assertFalse(cfg.hakuspace_settings_llm_assist)
                runner = AgentRunner(cfg, build_default_registry(cfg), NoInference())
                with patch.dict(os.environ, {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}):
                    read_res = runner.run("What is Hikai agent model?")
                    self.assertEqual(read_res.steps_taken, 0)
                    self.assertIn("agent.env.model", read_res.answer)
                    mut_res = runner.run("Set HakuSpace agent port to 9090")
                    self.assertEqual(mut_res.tool_calls, [])
                    self.assertIn("read-only", mut_res.answer)

    def test_interrupted_update_fails_closed(self):
        with TemporaryDirectory(prefix="tensey-p21-interrupted-") as area:
            root = Path(area)
            repo = self._clone_repo(root)

            for mode in ("symlink", "copy"):
                clear_capability_cache()
                home = root / f"home-{mode}"
                bin_dir = home / ".local/bin"
                env = _deploy_env(home, repo)
                subprocess.run(
                    ["bash", str(repo / "scripts/core.sh"), "--mode", mode],
                    env=env, check=True, capture_output=True, text=True, timeout=30,
                )

                orig_providers = (bin_dir / ".hakuspace-settings-providers.json").read_text(encoding="utf-8")
                orig_owner = (bin_dir / ".hakuspace-settings-owner.json").read_text(encoding="utf-8")
                orig_shell = (bin_dir / ".hakuspace-settings.json").read_text(encoding="utf-8")
                try:
                    # Stale providers receipt (interrupted after core + shell publish)
                    stale_providers = json.loads(orig_providers)
                    stale_providers["revision"] = "0" * 64
                    (bin_dir / ".hakuspace-settings-providers.json").write_text(
                        json.dumps(stale_providers), encoding="utf-8",
                    )
                    self.assertEqual(
                        query_agent_settings("get", ["runtime.cava.enabled"], bin_dir=bin_dir)["status"],
                        "invalid_attestation",
                    )
                    self.assertNotEqual(_run_metadata_check(repo, bin_dir, mode).returncode, 0)

                    # Stale owner receipt detected by HakuSpace deployment validator
                    (bin_dir / ".hakuspace-settings-providers.json").write_text(orig_providers, encoding="utf-8")
                    stale_owner = json.loads(orig_owner)
                    stale_owner["revision"] = "0" * 64
                    (bin_dir / ".hakuspace-settings-owner.json").write_text(
                        json.dumps(stale_owner), encoding="utf-8",
                    )
                    owner_check = _run_metadata_check(repo, bin_dir, mode)
                    self.assertNotEqual(owner_check.returncode, 0)
                    self.assertIn(".hakuspace-settings-owner.json", owner_check.stderr)

                    # Stale shell receipt
                    (bin_dir / ".hakuspace-settings-owner.json").write_text(orig_owner, encoding="utf-8")
                    stale_shell = json.loads(orig_shell)
                    stale_shell["revision"] = "0" * 64
                    (bin_dir / ".hakuspace-settings.json").write_text(json.dumps(stale_shell), encoding="utf-8")
                    self.assertEqual(
                        query_agent_settings("capabilities", complete=True, bin_dir=bin_dir)["status"],
                        "invalid_attestation",
                    )
                    self.assertEqual(
                        query_agent_settings("get", ["shell.sound.volume"], bin_dir=bin_dir)["status"],
                        "invalid_attestation",
                    )
                finally:
                    (bin_dir / ".hakuspace-settings-providers.json").write_text(orig_providers, encoding="utf-8")
                    (bin_dir / ".hakuspace-settings-owner.json").write_text(orig_owner, encoding="utf-8")
                    (bin_dir / ".hakuspace-settings.json").write_text(orig_shell, encoding="utf-8")

                if mode == "copy":
                    ctl = bin_dir / "hikai_runtime_state_ctl.py"
                    orig_ctl = ctl.read_bytes()
                    try:
                        ctl.write_bytes(orig_ctl + b"\n# partial-copy\n")
                        self.assertEqual(
                            query_agent_settings("get", ["runtime.cava.enabled"], bin_dir=bin_dir)["status"],
                            "controller_digest_mismatch",
                        )
                    finally:
                        ctl.write_bytes(orig_ctl)

    def test_backup_rollback_and_unlink_preserve_owner_worker_receipt(self):
        with TemporaryDirectory(prefix="tensey-p21-rollback-") as area:
            root = Path(area)
            repo = self._clone_repo(root)
            head_commit = _git(repo, "rev-parse", "HEAD")

            # Verify registry_get_managed_destinations includes owner-worker receipt.
            home_copy = root / "home-copy"
            env_copy = _deploy_env(home_copy, repo)
            dests = subprocess.run(
                ["bash", "-e", "-c",
                 f"source {json.dumps(str(repo / 'scripts/variables.sh'))}; registry_get_managed_destinations"],
                env=env_copy, check=True, capture_output=True, text=True, timeout=30,
            ).stdout.splitlines()
            for name in RECEIPT_NAMES:
                self.assertIn(str(home_copy / ".local/bin" / name), dests)

            # Deploy old 4ef4e1d5 in copy mode, then upgrade to HEAD creating one Backup_*.
            _git(repo, "checkout", "--quiet", STALE_BASELINE_COMMIT)
            subprocess.run(
                ["bash", str(repo / "scripts/core.sh"), "--mode", "copy"],
                env=env_copy, check=True, capture_output=True, text=True, timeout=30,
            )
            bin_copy = home_copy / ".local/bin"
            old_rev = json.loads((bin_copy / ".hakuspace-settings-owner.json").read_text(encoding="utf-8"))["revision"]
            self.assertEqual(query_agent_settings("capabilities", complete=True, bin_dir=bin_copy)["total"], 61)

            _git(repo, "checkout", "--quiet", head_commit)
            subprocess.run(
                ["bash", str(repo / "scripts/core.sh"), "--mode", "copy"],
                env=env_copy, check=True, capture_output=True, text=True, timeout=30,
            )
            new_rev = json.loads((bin_copy / ".hakuspace-settings-owner.json").read_text(encoding="utf-8"))["revision"]
            self.assertNotEqual(old_rev, new_rev)
            backups = sorted((home_copy / ".backup").glob("Backup_*"))
            self.assertEqual(len(backups), 1)
            for name in RECEIPT_NAMES:
                self.assertTrue((backups[0] / ".local/bin" / name).is_file(), f"missing backup {name}")

            # Roll back to Backup_* and confirm all 4 receipts (including owner-worker) restore cleanly.
            rb = subprocess.run(
                ["bash", str(repo / "rollback.sh")],
                env=env_copy, input="y\n", capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(rb.returncode, 0, rb.stdout + rb.stderr)
            rb_backups = sorted((home_copy / ".backup").glob("Rollback_Backup_*"))
            self.assertEqual(len(rb_backups), 1)
            for name in RECEIPT_NAMES:
                saved = json.loads((rb_backups[0] / ".local/bin" / name).read_text(encoding="utf-8"))
                restored = json.loads((bin_copy / name).read_text(encoding="utf-8"))
                self.assertEqual(saved["revision"], new_rev)
                self.assertEqual(restored["revision"], old_rev)

            clear_capability_cache()
            restored_cap = query_agent_settings("capabilities", complete=True, bin_dir=bin_copy)
            self.assertEqual(restored_cap["status"], "ok")
            self.assertEqual(restored_cap["total"], 61)

            # Verify unlink_core removes all 4 receipts including owner-worker receipt in symlink mode.
            home_sym = root / "home-sym"
            env_sym = _deploy_env(home_sym, repo)
            subprocess.run(
                ["bash", str(repo / "scripts/core.sh"), "--mode", "symlink"],
                env=env_sym, check=True, capture_output=True, text=True, timeout=30,
            )
            subprocess.run(
                ["bash", str(repo / "scripts/unlink.sh"), "core"],
                env=env_sym, check=True, capture_output=True, text=True, timeout=30,
            )
            bin_sym = home_sym / ".local/bin"
            for name in RECEIPT_NAMES:
                self.assertFalse((bin_sym / name).exists(), f"{name} left behind after unlink")
            self.assertFalse((bin_sym / "hikai_settings_ctl.py").exists())


if __name__ == "__main__":
    unittest.main()
