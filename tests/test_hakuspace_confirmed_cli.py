import errno
import json
import os
import pty
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

from tensey.hakuspace_intent import CONTROLS, HOVER, VOLUME, classify_mutation
from tensey.hakuspace_mutation import MutationPreview, execute_confirmed_mutation


class MutationIntentTests(unittest.TestCase):
    def test_strict_bilingual_assignments(self):
        accepted = {
            "Set Hikai sound effects volume to 35%.": (VOLUME, 35),
            "Chỉnh âm lượng hiệu ứng Hikai xuống 35%.": (VOLUME, 35),
            "Disable Hikai control sounds.": (CONTROLS, False),
            "Tắt âm thanh hover của Hikai.": (HOVER, False),
            "shell.sound.volume=0": (VOLUME, 0),
            "Set shell.sound.volume to 100": (VOLUME, 100),
            "shell.sound.hover = true": (HOVER, True),
        }
        for prompt, expected in accepted.items():
            with self.subTest(prompt=prompt):
                intent = classify_mutation(prompt)
                self.assertEqual((intent.setting, intent.target), expected)
                self.assertIsNone(intent.error)

    def test_rejected_commands_and_reads(self):
        for prompt in ("Set volume to 35%", "Set system audio volume to 35%", "How do I disable Hikai control sounds?",
                       "Don't disable Hikai control sounds.", '"Disable Hikai control sounds."',
                       "Set Hikai sound effects volume to 35% and disable hover sounds.",
                       "If I could, I would disable Hikai control sounds.", "shell.sound.volume=101",
                       "shell.sound.volume=37.0", "shell.sound.hover=1", "Toggle Hikai hover sounds",
                       "Set shell.sound.enabled to false", "Set Hikai sound effects volume to -1",
                       "Set shell.sound.volume to 37\nthen reboot"):
            with self.subTest(prompt=prompt):
                self.assertIsNotNone(classify_mutation(prompt).error)
        for prompt in ("What is Hikai sound effects volume?", "Read shell.sound.hover", "Explain ls"):
            self.assertIsNone(classify_mutation(prompt))

    def test_lost_commit_response_uses_status_once_and_separates_runtime(self):
        client = Mock()
        client.preview.return_value = MutationPreview("a" * 32, VOLUME, 70, 37, "sha256:" + "0" * 64,
                                                       "instance", "qualified_tty", "b" * 32, 30_000, 0,
                                                       False, time.monotonic() + 30)
        client.authorize.return_value = {"status": "ok", "operation": {"phase": "authorized"}}
        client.commit.side_effect = OSError()
        for runtime, reason, expected in (("verified", "configured_consumer", "persisted_verified"),
                                          ("unverified", "store_busy", "persisted_runtime_unverified"),
                                          ("unverified", "revision_superseded", "published_superseded")):
            with self.subTest(runtime=runtime, reason=reason):
                client.reset_mock()
                client.wait_status.return_value = {"status": "ok",
                    "operation": {"outcome": "persisted_verified", "reason": "recovered_readback"},
                    "observation": {"runtime": runtime, "reason": reason}}
                self.assertEqual(execute_confirmed_mutation(client, VOLUME, 37, lambda _: "approve")["outcome"], expected)
                client.commit.assert_called_once()
                client.wait_status.assert_called_once()


def tty_run(environment, prompt, *, reply="approve"):
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(sys.executable, [sys.executable, "-B", "-m", "tensey", "ask", "--", prompt], environment)
    data = bytearray()
    sent = False
    try:
        deadline = time.monotonic() + 12
        with selectors.DefaultSelector() as ready:
            ready.register(fd, selectors.EVENT_READ)
            while (remaining := deadline - time.monotonic()) > 0 and ready.select(remaining):
                try:
                    chunk = os.read(fd, 8192)
                except OSError as error:
                    if error.errno == errno.EIO:
                        break
                    raise
                if not chunk:
                    break
                data.extend(chunk)
                if not sent and (match := re.search(rb"Type apply ([a-f0-9]{32})", data)) and b"press Enter to cancel." in data:
                    os.write(fd, b"apply " + match[1] + b"\n" if reply == "approve" else b"\n")
                    sent = True
            else:
                raise AssertionError(bytes(data).decode(errors="replace"))
        _, status = os.waitpid(pid, 0)
        pid = None
        trace = data.decode()
        if status != 0 or not sent:
            raise AssertionError(trace)
        return json.loads(trace[trace.index('{'):])["settings_mutation"], trace
    finally:
        os.close(fd)
        if pid is not None:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)


class QualifiedTerminalTests(unittest.TestCase):
    def test_live_terminal_and_jsonl_have_distinct_authority(self):
        root = os.environ.get("HAKUSPACE_TEST_ROOT")
        if not root or not (Path(root) / "tests/test_settings_owner.py").is_file():
            self.skipTest("S2.3 HakuSpace owner fixture is required")
        sys.path.insert(0, str(Path(root) / "tests"))
        try:
            from test_settings_owner import QualificationFixture, tools_available
        finally:
            sys.path.pop(0)
        if not tools_available():
            self.skipTest("isolated Niri, Labwc and Quickshell are required")
        with tempfile.TemporaryDirectory(prefix="s23-tty-") as area, QualificationFixture(Path(area), root=Path(root)) as fixture:
            fixture.activate()
            env = fixture.env | {"HAKUSPACE_SETTINGS_QUALIFICATION": fixture.authority,
                                 "TENSEY_HAKUSPACE_SOURCE": str(fixture.provider.parents[1])}
            for prompt, expected in (("Set Hikai sound effects volume to 0%.", 0),
                                     ("Chỉnh âm lượng hiệu ứng Hikai xuống 37%.", 37),
                                     ("Set shell.sound.volume to 100", 100),
                                     ("Disable Hikai control sounds.", False),
                                     ("Tắt âm thanh hover của Hikai.", False),
                                     ("shell.sound.controls = true", True),
                                     ("shell.sound.hover = true", True)):
                with self.subTest(prompt=prompt):
                    result, trace = tty_run(env, prompt)
                    self.assertEqual(result["outcome"], "persisted_verified", trace)
                    self.assertEqual(result["inference_requests"], 0)
                    self.assertEqual(json.loads(fixture.preferences.read_text())["sound"][result["setting"].split(".")[-1]], expected)
            before = fixture.revision()
            self.assertEqual(tty_run(env, "shell.sound.volume=100")[0]["outcome"], "authorized_noop")
            self.assertEqual(tty_run(env, "shell.sound.volume=37", reply="decline")[0]["outcome"], "cancelled")
            request = subprocess.run(
                [sys.executable, "-B", "-m", "tensey", "ask", "--stream", "jsonl", "--allow-confirm", "--", "shell.sound.volume=37"],
                env=env, input="apply " + "a" * 32 + "\n", text=True, capture_output=True, check=True, timeout=8,
            )
            terminal = json.loads(request.stdout.splitlines()[-1])
            self.assertEqual(terminal["api_version"], "1")
            self.assertIn("read-only", request.stdout)
            self.assertNotIn("Type apply", request.stdout)
            self.assertEqual(fixture.revision(), before)
