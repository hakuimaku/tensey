"""V6-P2.2 isolated release-candidate packaging, CLI JSONL v1, and symlink recovery tests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tensey.config import load_config
from tensey.hakuspace_v4 import clear_capability_cache, query_agent_settings


TENSEY_REPO = Path("/mnt/Data/dev/tensey")
HAKUSPACE_REPO = Path("/home/hakuimaku/hakuspace")
STALE_BASELINE_COMMIT = "4ef4e1d5b2b355a36eec4a9bc7b6f473c9e90dd3"
RECEIPT_NAMES = (
    ".hakuspace-core.json",
    ".hakuspace-settings.json",
    ".hakuspace-settings-owner.json",
    ".hakuspace-settings-providers.json",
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
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()


def _metadata_check(repo: Path, deployed_bin: Path, mode: str) -> subprocess.CompletedProcess[str]:
    script = (
        f"source {json.dumps(str(repo / 'scripts/variables.sh'))}; "
        f"registry_core_files | {json.dumps(sys.executable)} "
        f"{json.dumps(str(repo / 'scripts/core_metadata.py'))} "
        f"{json.dumps(str(repo / 'src/core'))} --deployed-bin {json.dumps(str(deployed_bin))} "
        f"--deploy-mode {mode}"
    )
    return subprocess.run(["bash", "-e", "-o", "pipefail", "-c", script], capture_output=True, text=True, timeout=30)


class ReleaseCandidateP22Tests(unittest.TestCase):
    def setUp(self):
        clear_capability_cache()

    def _clone_hakuspace(self, area: Path) -> Path:
        repo = area / "hakuspace"
        subprocess.run(
            ["git", "clone", "--quiet", "--no-hardlinks", str(HAKUSPACE_REPO), str(repo)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return repo

    def test_symlink_topology_upgrade_fail_closed_and_coordinated_recovery(self):
        with TemporaryDirectory(prefix="tensey-p22-symlink-") as area:
            root = Path(area)
            repo = self._clone_hakuspace(root)
            head_commit = _git(repo, "rev-parse", "HEAD")

            # Replicate real machine symlink topology starting from 4ef4e1d5 (132 scripts, 61 reads).
            _git(repo, "checkout", "--quiet", STALE_BASELINE_COMMIT)
            home = root / "home"
            bin_dir = home / ".local/bin"
            env = _deploy_env(home, repo)
            subprocess.run(
                ["bash", str(repo / "scripts/core.sh"), "--mode", "symlink"],
                env=env, check=True, capture_output=True, text=True, timeout=30,
            )
            old_rev = json.loads((bin_dir / ".hakuspace-core.json").read_text(encoding="utf-8"))["revision"]

            # Upgrade repo + symlink deployment to HEAD (134 scripts, 6 providers, 84 reads).
            _git(repo, "checkout", "--quiet", head_commit)
            subprocess.run(
                ["bash", str(repo / "scripts/core.sh"), "--mode", "symlink"],
                env=env, check=True, capture_output=True, text=True, timeout=30,
            )
            upgraded_check = _metadata_check(repo, bin_dir, "symlink")
            self.assertEqual(upgraded_check.returncode, 0, upgraded_check.stderr)
            self.assertIn("134 scripts", upgraded_check.stdout)
            new_rev = json.loads((bin_dir / ".hakuspace-core.json").read_text(encoding="utf-8"))["revision"]
            self.assertNotEqual(old_rev, new_rev)
            for name in RECEIPT_NAMES:
                self.assertEqual(json.loads((bin_dir / name).read_text(encoding="utf-8"))["revision"], new_rev)

            clear_capability_cache()
            cap_new = query_agent_settings("capabilities", complete=True, bin_dir=bin_dir)
            self.assertEqual(cap_new["status"], "ok")
            self.assertEqual(cap_new["mode"], "symlink")
            self.assertEqual(cap_new["total"], 84)

            # Roll back ~/.local/bin while source checkout stays at HEAD: must fail closed.
            rb = subprocess.run(
                ["bash", str(repo / "rollback.sh")],
                env=env, input="y\n", capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(rb.returncode, 0, rb.stdout + rb.stderr)
            clear_capability_cache()
            self.assertEqual(
                query_agent_settings("capabilities", complete=True, bin_dir=bin_dir)["status"],
                "conflicting_source_catalog",
            )

            # Coordinate source checkout back to STALE_BASELINE_COMMIT: symlink topology recovers cleanly.
            _git(repo, "checkout", "--quiet", STALE_BASELINE_COMMIT)
            recovered_check = _metadata_check(repo, bin_dir, "symlink")
            self.assertEqual(recovered_check.returncode, 0, recovered_check.stderr)
            self.assertIn("132 scripts", recovered_check.stdout)
            for name in RECEIPT_NAMES:
                self.assertEqual(json.loads((bin_dir / name).read_text(encoding="utf-8"))["revision"], old_rev)
            clear_capability_cache()
            cap_old = query_agent_settings("capabilities", complete=True, bin_dir=bin_dir)
            self.assertEqual(cap_old["status"], "ok")
            self.assertEqual(cap_old["mode"], "symlink")
            self.assertEqual(cap_old["total"], 61)

            # Re-forward checkout + symlink deploy cleanly restores 134 scripts and 84 reads.
            _git(repo, "checkout", "--quiet", head_commit)
            subprocess.run(
                ["bash", str(repo / "scripts/core.sh"), "--mode", "symlink"],
                env=env, check=True, capture_output=True, text=True, timeout=30,
            )
            clear_capability_cache()
            reforward_cap = query_agent_settings("capabilities", complete=True, bin_dir=bin_dir)
            self.assertEqual(reforward_cap["status"], "ok")
            self.assertEqual(reforward_cap["total"], 84)

    def test_isolated_package_build_cli_jsonl_v1_and_env_compatibility(self):
        with TemporaryDirectory(prefix="tensey-p22-pkg-") as area:
            root = Path(area)
            repo = self._clone_hakuspace(root)
            home = root / "home"
            bin_dir = home / ".local/bin"
            deploy_env = _deploy_env(home, repo)
            subprocess.run(
                ["bash", str(repo / "scripts/core.sh"), "--mode", "symlink"],
                env=deploy_env, check=True, capture_output=True, text=True, timeout=30,
            )

            env_file = home / ".config/tensey/.env"
            env_file.parent.mkdir(parents=True, exist_ok=True)
            env_text = (
                "TENSEY_MODEL=3b\n"
                "TENSEY_LEVEL=low\n"
                "TENSEY_PORT=8089\n"
                "TENSEY_MAX_TEMP_C=82.0\n"
                "TENSEY_MIN_AVAIL_RAM_MB=2560\n"
            )
            env_file.write_text(env_text, encoding="utf-8")
            env_digest = hashlib.sha256(env_file.read_bytes()).hexdigest()

            parsed_cfg = load_config(env_file=env_file)
            self.assertEqual(parsed_cfg.profile.name, "balanced/low")
            self.assertFalse(parsed_cfg.hakuspace_settings_llm_assist)
            self.assertFalse(parsed_cfg.open_tools)

            has_pkg_tools = all(
                importlib.util.find_spec(mod) is not None for mod in ("venv", "pip", "setuptools")
            )
            if has_pkg_tools:
                venv_dir = root / "venv"
                subprocess.run(
                    [sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)],
                    check=True, capture_output=True, text=True, timeout=60,
                )
                venv_py = venv_dir / "bin/python"
                install = subprocess.run(
                    [str(venv_py), "-m", "pip", "install", "--no-build-isolation", "--no-deps",
                     "--ignore-installed", str(TENSEY_REPO)],
                    capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(install.returncode, 0, install.stdout + install.stderr)
                pkg_check = subprocess.run(
                    [str(venv_py), "-c",
                     "import importlib.resources as r, tensey; "
                     "ctx = sorted(p.name for p in r.files('tensey.context').iterdir()); "
                     "assert 'hakuspace.md' in ctx and 'persona.md' in ctx, ctx"],
                    check=True, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(pkg_check.returncode, 0, pkg_check.stderr)
                cli_cmd = [str(venv_dir / "bin/tensey")]
                help_out = subprocess.run([*cli_cmd, "--help"], check=True, capture_output=True, text=True, timeout=30)
                self.assertIn("ask", help_out.stdout)
            else:
                cli_cmd = [sys.executable, "-m", "tensey"]

            cli_env = {
                "HOME": str(home),
                "XDG_CONFIG_HOME": str(home / ".config"),
                "HAKU_BIN_DIR": str(bin_dir),
                "PATH": os.environ["PATH"],
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            if cli_cmd[0] == sys.executable:
                cli_env["PYTHONPATH"] = str(TENSEY_REPO)

            def _ask_jsonl(prompt: str) -> list[dict]:
                proc = subprocess.run(
                    [*cli_cmd, "ask", "--stream", "jsonl", prompt],
                    env=cli_env,
                    cwd=str(root),
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
                self.assertTrue(lines)
                self.assertTrue(all(ev.get("api_version") == "1" for ev in lines))
                self.assertEqual(lines[-1]["event"], "result")
                return lines

            ev_en = _ask_jsonl("What is Hikai agent model?")
            self.assertEqual([e["event"] for e in ev_en], ["start", "tool_start", "tool_end", "result"])
            self.assertEqual(ev_en[-1]["steps_taken"], 0)
            self.assertIn("agent.env.model", ev_en[-1]["answer"])
            self.assertIn('"3b"', ev_en[-1]["answer"])

            ev_vi = _ask_jsonl("Nhiệt độ ánh sáng đêm trên HakuSpace hiện tại là gì?")
            self.assertEqual([e["event"] for e in ev_vi], ["start", "tool_start", "tool_end", "result"])
            self.assertEqual(ev_vi[-1]["steps_taken"], 0)
            self.assertIn("4000 K", ev_vi[-1]["answer"])

            ev_mut = _ask_jsonl("Set HakuSpace agent port to 9090")
            self.assertEqual([e["event"] for e in ev_mut], ["start", "result"])
            self.assertEqual(ev_mut[-1]["steps_taken"], 0)
            self.assertEqual(ev_mut[-1]["tool_calls"], [])
            self.assertIn("read-only", ev_mut[-1]["answer"])

            ev_off = _ask_jsonl("Does HakuSpace currently prevent the screen from sleeping while idle?")
            self.assertEqual([e["event"] for e in ev_off], ["start", "result"])
            self.assertEqual(ev_off[-1]["steps_taken"], 0)
            self.assertEqual(ev_off[-1]["tool_calls"], [])
            self.assertIn("Specify", ev_off[-1]["answer"])

            self.assertEqual(hashlib.sha256(env_file.read_bytes()).hexdigest(), env_digest)
            self.assertEqual(sorted(p.name for p in (home / ".config/tensey").iterdir()), [".env"])


if __name__ == "__main__":
    unittest.main()
