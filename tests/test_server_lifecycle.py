import io
import json
import os
import subprocess
import tempfile
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
from ipaddress import ip_address
from pathlib import Path
from threading import Event
from unittest.mock import patch

from tensey.cli import cmd_ask, cmd_doctor, cmd_server, cmd_status
from tensey.config import load_config
from tensey.hardware import HardwareGuardError, HardwareStatus
from tensey.llm_client import LlamaServerClient, LlamaServerError
from tensey.llm_supervisor import memory_cgroup
from tensey.protocol import emit_jsonl
from tensey.server_runtime import (
    STARTUP_LOG_LIMIT, Process, StartupSettings, endpoint_at, gpu_diagnostics, inspect_scope, read_process,
)
from tests.server_fixture import SYNTHETIC_ELF, SYNTHETIC_GGUF, ServerHost


RAW_HEALTH = LlamaServerClient.health
HEALTHY = HardwareStatus(45, "fixture", 12000, 16000, True, "fixture")
TENSOR_LOAD = b"load_tensors: loading model tensors, this can take a while...\n"
LAYER_SUMMARY = b"load_tensors: offloaded 4/24 layers to GPU\n"
GPU_LOG = TENSOR_LOAD + LAYER_SUMMARY + b"load_tensors:      Vulkan0 model buffer size =  304.25 MiB\n"


class TestModelSwitching(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "HOME": str(self.root), "XDG_DATA_HOME": str(self.root), "XDG_RUNTIME_DIR": str(self.root),
            "XDG_CONFIG_HOME": str(self.root),
        }, clear=True))
        self.binary = self.root / "llama-server"
        self.binary.write_bytes(SYNTHETIC_ELF)
        self.binary.chmod(0o700)
        self.host = ServerHost(self, self.root)
        self.fast = self.client("fast")
        self.balanced = self.client("balanced")

    def client(self, model, **config_changes):
        config = replace(load_config(model), server_bin=self.binary, **config_changes)
        model_path = config.profile.model_path
        if not model_path.exists():
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model_path.write_bytes(SYNTHETIC_GGUF)
        return LlamaServerClient(config)

    def state(self):
        return json.loads(self.fast.config.state_file.read_text())

    def gpu_client(self, layers, **changes):
        profile = replace(self.fast.config.profile, gpu_layers=layers)
        return LlamaServerClient(replace(self.fast.config, profile=profile, **changes))

    def set_startup_log(self, output):
        def spawn(argv, **kwargs):
            os.write(kwargs["stdout"].fileno(), output)
            return self.host.spawn(argv, **kwargs)
        self.host.popen.side_effect = spawn

    def test_alias_and_request_only_changes_reuse_scope(self):
        self.fast.ensure_running()
        state = self.state()
        alias = self.client("1.5b")
        alias.config = replace(
            alias.config, request_timeout_s=5, startup_timeout_s=5, persona_mode="off",
            profile=replace(alias.config.profile, max_tokens=99, chat_max_tokens=101, max_steps=2),
        )
        alias.ensure_running()
        self.assertEqual(self.state(), state)
        self.assertEqual(alias.read_pid(), state["pid"])
        self.assertEqual(len(self.host.launches), 1)
        self.assertEqual(len(self.host.verified_memory), 2)

    def test_per_model_override_changes_only_effective_runtime_identity(self):
        self.fast.ensure_running()
        cpu = self.state()
        with patch.dict(os.environ, {"TENSEY_POWER_GPU_LAYERS": "8"}):
            self.client("1.5b").ensure_running()
        self.assertEqual(self.state(), cpu)

        self.set_startup_log(GPU_LOG)
        with patch.dict(os.environ, {"TENSEY_GPU_LAYERS": "0", "TENSEY_FAST_GPU_LAYERS": "4"}):
            gpu = self.client("1.5b")
            gpu.ensure_running()
        active = self.state()
        self.assertNotEqual(active["pid"], cpu["pid"])
        self.assertEqual(active["gpu_layers"], 4)
        self.assertEqual(active["offloaded_gpu_layers"], 4)
        self.assertNotIn(cpu["scope"], self.host.scopes)
        argv = self.host.launches[-1]
        self.assertEqual(argv[argv.index("--n-gpu-layers") + 1], "4")

        with patch.dict(os.environ, {"TENSEY_GPU_LAYERS": "4", "TENSEY_POWER_GPU_LAYERS": "1"}):
            self.client("fast").ensure_running()
        self.assertEqual(self.state(), active)

        with patch.dict(os.environ, {"TENSEY_GPU_LAYERS": "4", "TENSEY_FAST_GPU_LAYERS": "0"}):
            self.client("fast").ensure_running()
        self.assertNotEqual(self.state()["pid"], active["pid"])
        self.assertNotIn(active["scope"], self.host.scopes)
        argv = self.host.launches[-1]
        self.assertEqual(argv[argv.index("--n-gpu-layers") + 1], "0")
        self.assertEqual(argv[argv.index("--device") + 1], "none")

    def test_server_settings_changes_replace_only_after_previous_stop(self):
        self.fast.ensure_running()
        old = self.state()
        bind_host = LlamaServerClient(replace(self.fast.config, host="127.0.0.2"))
        bind_port = LlamaServerClient(replace(bind_host.config, port=9890))
        reserve = LlamaServerClient(replace(bind_port.config, min_avail_ram_mb=3900))
        for client in (bind_host, bind_port, reserve):
            with self.subTest(host=client.config.host, port=client.config.port, reserve=client.config.min_avail_ram_mb):
                client.ensure_running()
                new = self.state()
                self.assertNotEqual(new["scope"], old["scope"])
                self.assertEqual(new["host"], client.config.host)
                self.assertEqual(new["port"], client.config.port)
                self.assertEqual(new["reserve_mb"], client.config.min_avail_ram_mb)
                self.assertEqual(self.host.events[-3:], [
                    ("stop", old["scope"]), ("admit", new["reserve_mb"], new["memory_max_mb"]), "launch",
                ])
                self.assertEqual(set(self.host.scopes), {new["scope"]})
                old = new

    def test_changed_threads_and_model_args_replace(self):
        self.fast.ensure_running()
        state = self.state()
        changed_threads = LlamaServerClient(replace(
            self.fast.config, profile=replace(self.fast.config.profile, threads=3),
        ))
        changed_threads.ensure_running()
        self.assertEqual(self.state()["threads"], 3)
        self.assertIn(("stop", state["scope"]), self.host.events)
        state = self.state()
        model = changed_threads.config.profile.model_spec
        with patch.dict("tensey.models.MODELS", {"fast": replace(model, disable_thinking=False)}):
            changed_threads.ensure_running()
        self.assertEqual(self.state()["model_args"], ["--jinja", "--no-mmproj"])
        self.assertIn(("stop", state["scope"]), self.host.events)

    def test_checkpoint_and_executable_replaced_at_the_same_path(self):
        self.fast.ensure_running()
        for path, replacement in ((self.fast.config.profile.model_path, SYNTHETIC_GGUF), (self.binary, SYNTHETIC_ELF)):
            with self.subTest(path=path.name):
                old = self.state()
                staging = path.with_suffix(".new")
                staging.write_bytes(replacement)
                staging.chmod(0o700)
                staging.replace(path)
                self.fast.ensure_running()
                new = self.state()
                self.assertEqual(new["model_path"], old["model_path"])
                self.assertEqual(new["server_bin"], old["server_bin"])
                self.assertIn(("stop", old["scope"]), self.host.events)
                key = "executable_identity" if path == self.binary else "model_identity"
                self.assertNotEqual(new[key], old[key])

    def test_gpu_layer_and_executable_changes_use_safe_replacement(self):
        self.fast.ensure_running()
        old = self.state()
        self.set_startup_log(GPU_LOG)
        gpu = self.gpu_client(4)
        self.assertNotEqual(
            StartupSettings.from_config(gpu.config).identity, StartupSettings.from_config(self.fast.config).identity,
        )
        new_bin = self.root / "llama-server-vulkan"
        new_bin.write_bytes(SYNTHETIC_ELF)
        new_bin.chmod(0o700)
        for target in (gpu, self.gpu_client(8), self.gpu_client(8, server_bin=new_bin), self.fast):
            layers = target.config.profile.gpu_layers
            with self.subTest(binary=target.config.server_bin, layers=layers):
                target.ensure_running()
                current = self.state()
                self.assertEqual(current["gpu_layers"], layers)
                self.assertEqual(current["offloaded_gpu_layers"], 4 if layers else 0)
                self.assertEqual(current["server_bin"], str(target.config.server_bin))
                self.assertEqual(current["memory_max_mb"], old["memory_max_mb"])
                self.assertEqual(self.host.events[-3:], [
                    ("stop", old["scope"]), ("admit", old["reserve_mb"], old["memory_max_mb"]), "launch",
                ])
                argv = self.host.launches[-1]
                self.assertEqual(argv[argv.index("--n-gpu-layers") + 1], str(layers))
                self.assertEqual("--device" in argv, layers == 0)
                if layers:
                    self.assertEqual(argv[argv.index("--log-verbosity") + 1], "4")
                self.assertIn("--property=MemorySwapMax=0", argv)
                self.assertEqual(set(self.host.scopes), {current["scope"]})
                target.ensure_running()
                self.assertEqual(self.state(), current)
                old = current

    def test_pre_gpu_state_is_replaced_under_existing_ownership_rules(self):
        self.fast.ensure_running()
        old = self.state()
        old.pop("gpu_layers")
        old.pop("offloaded_gpu_layers")
        self.fast.config.state_file.write_text(json.dumps(old))
        self.assertEqual(self.fast.read_pid(), old["pid"])
        self.fast.ensure_running()
        self.assertIn(("stop", old["scope"]), self.host.events)
        self.assertEqual(self.state()["offloaded_gpu_layers"], 0)

    def test_gpu_startup_rejects_missing_stale_and_dry_run_evidence_with_cleanup(self):
        gpu = self.gpu_client(4)
        gpu.config.pid_file.parent.mkdir(parents=True, exist_ok=True)
        gpu.config.log_file.write_bytes(GPU_LOG)
        for output in (
            b"",
            TENSOR_LOAD + b"load_tensors: offloaded 0/24 layers to GPU\n",
            TENSOR_LOAD + LAYER_SUMMARY + b"load_tensors:  Vulkan_Host model buffer size =  304.25 MiB\n",
            TENSOR_LOAD + LAYER_SUMMARY + b"load_tensors:       Vulkan0 model buffer size =    0.00 MiB\n",
            b"print_info: no_alloc              = 1\n" + GPU_LOG,
            GPU_LOG + TENSOR_LOAD,
            GPU_LOG + b"x" * STARTUP_LOG_LIMIT,
        ):
            with self.subTest(output_size=len(output)), self.assertRaisesRegex(LlamaServerError, "positive GPU layer"):
                self.set_startup_log(output)
                gpu.ensure_running(startup_timeout_s=0.12)
            self.assertFalse(gpu.config.pid_file.exists())
            self.assertFalse(gpu.config.state_file.exists())
            self.assertEqual(self.host.scopes, {})
        self.set_startup_log(b"print_info: no_alloc = 0\n" + GPU_LOG)
        gpu.ensure_running()
        self.assertEqual(self.state()["offloaded_gpu_layers"], 4)

    def test_gpu_diagnostics_keep_requested_and_verified_offload_distinct(self):
        gpu = self.gpu_client(8)
        self.set_startup_log(GPU_LOG)
        gpu.ensure_running()
        self.assertEqual(self.state()["gpu_layers"], 8)
        with patch.dict(os.environ, {"TENSEY_GPU_LAYERS": "4", "TENSEY_FAST_GPU_LAYERS": "16"}):
            next_config = self.client("1.5b").config
        output = subprocess.CompletedProcess(
            [], 0, "Available devices:\n  Vulkan0: Intel Iris Xe Graphics (1024 MiB, 512 MiB free)\n", "",
        )
        with (
            patch("tensey.cli.check_hardware", return_value=HEALTHY),
            patch("tensey.setup.check_hardware", return_value=HEALTHY),
            patch("tensey.setup._server_version", return_value="fixture"),
            patch("tensey.server_runtime.subprocess.run", return_value=output) as probe,
        ):
            with redirect_stdout(io.StringIO()) as status:
                self.assertEqual(cmd_status(next_config), 0)
            with redirect_stdout(io.StringIO()) as doctor:
                self.assertEqual(cmd_doctor(next_config), 0)
        status_info = json.loads(status.getvalue())
        doctor_server = json.loads(doctor.getvalue())["server"]
        self.assertEqual(status_info["server_bin"], str(self.binary))
        self.assertEqual(doctor_server["bin_path"], str(self.binary))
        self.assertEqual(doctor_server["gpu"], status_info["gpu"])
        info = status_info["gpu"]
        self.assertEqual(
            (info["configured_layers"], info["requested_mode"], info["active_requested_layers"], info["offloaded_layers"]),
            (16, "gpu_offload", 8, 4),
        )
        self.assertEqual(info["device_availability"], "available")
        self.assertEqual(
            [info[key] for key in ("model", "global_layers", "model_override_layers",
                                  "effective_layers", "configuration_source")],
            ["fast", 4, 16, 16, "model_override"],
        )
        self.assertEqual(info["devices"][0]["backend"], "Vulkan")
        self.assertEqual(info["devices"][0]["name"], "Vulkan0")
        self.assertEqual(info["warnings"], [])
        for call in probe.call_args_list:
            self.assertEqual(call.args[0], [self.binary, "--list-devices"])
            self.assertEqual(call.kwargs["timeout"], 3)

    def test_gpu_diagnostics_warn_for_missing_or_unconfirmed_devices(self):
        for output, availability in (
            ("Available devices:\n  (none)\n", "unavailable"),
            ("Available devices:\n  BLAS: OpenBLAS\n", "unknown"),
            ("unexpected probe output\n", "unknown"),
        ):
            with self.subTest(output=output), patch("tensey.server_runtime.subprocess.run") as run:
                run.return_value.stdout = output
                info = gpu_diagnostics(self.binary, 4, None)
                self.assertEqual(info["device_availability"], availability)
                self.assertEqual(info["devices"], [])
                self.assertIsNone(info["offloaded_layers"])
                self.assertTrue(info["warnings"])
        with patch("tensey.server_runtime.subprocess.run", side_effect=subprocess.TimeoutExpired([], 3)):
            info = gpu_diagnostics(self.binary, 0, None)
            self.assertEqual(info["requested_mode"], "cpu_only")
            self.assertEqual(info["device_availability"], "unknown")
            self.assertEqual(info["warnings"], [])

    def test_missing_invalid_or_conflicting_target_leaves_scope_active(self):
        self.fast.ensure_running()
        old = self.state()
        target = self.balanced.config.profile.model_path
        target.unlink()
        with self.assertRaisesRegex(LlamaServerError, "Model file not found"):
            self.balanced.ensure_running()
        target.write_bytes(b"GGUF")
        with self.assertRaisesRegex(LlamaServerError, "Invalid GGUF"):
            self.balanced.ensure_running()
        target.write_bytes(SYNTHETIC_GGUF)
        invalid_binary = self.root / "invalid-executable"
        invalid_binary.write_text("invalid binary")
        invalid_binary.chmod(0o700)
        with self.assertRaisesRegex(LlamaServerError, "Invalid llama-server ELF"):
            LlamaServerClient(replace(self.balanced.config, server_bin=invalid_binary)).ensure_running()
        foreign = LlamaServerClient(replace(self.balanced.config, port=9890))
        self.host.foreign.add(9890)
        with self.assertRaisesRegex(LlamaServerError, "untracked listener"):
            foreign.ensure_running()
        self.assertEqual(self.state(), old)
        self.assertEqual(self.fast.read_pid(), old["pid"])
        self.assertEqual(len(self.host.events), 2)

    def test_untracked_listener_and_untracked_scope_prevent_launch(self):
        self.host.foreign.add(self.fast.config.port)
        with self.assertRaisesRegex(LlamaServerError, "untracked listener"):
            self.fast.ensure_running()
        self.host.foreign.clear()
        self.host.extra_members.add(f"{self.fast._scope_prefix}-orphan.scope")
        with self.assertRaisesRegex(LlamaServerError, "untracked llama-server scope"):
            self.fast.ensure_running()
        self.host.health.assert_not_called()
        self.host.popen.assert_not_called()

    def test_legacy_scope_requires_supervisor_ownership_before_replacement(self):
        self.fast.ensure_running()
        legacy = self.host.as_legacy(self.fast)
        self.assertIsNone(self.fast.read_pid())
        with patch("tensey.llm_client.has_supervisor", return_value=False):
            with self.assertRaisesRegex(LlamaServerError, "Cannot verify the supervisor"):
                self.balanced.ensure_running()
        self.assertEqual(len(self.host.launches), 1)
        self.assertIn(legacy, self.host.scopes)
        self.balanced.ensure_running()
        self.assertIn(("stop", legacy), self.host.events)
        self.assertEqual(self.state()["state_version"], 2)

    def test_stale_pid_can_clear_but_malformed_or_recycled_identity_fails_closed(self):
        self.fast.config.pid_file.write_text("4444")
        self.fast.ensure_running()
        old = self.state()
        child = self.host.processes[old["pid"]]
        self.host.processes[child.pid] = Process(child.pid, child.parent, child.start_ticks + 1)
        self.assertIsNone(self.fast.read_pid())
        with self.assertRaisesRegex(LlamaServerError, "PID identity changed"):
            self.balanced.ensure_running()
        self.fast.config.state_file.write_text("{bad state")
        with self.assertRaisesRegex(LlamaServerError, "establish ownership"):
            self.fast.stop()
        self.assertEqual(len(self.host.events), 2)
        self.assertTrue(self.fast.config.pid_file.exists())

    def test_missing_pid_file_cannot_orphan_a_live_recorded_server(self):
        self.fast.ensure_running()
        old = self.state()
        self.fast.config.pid_file.unlink()
        with self.assertRaisesRegex(LlamaServerError, "PID file is missing for a live tracked server"):
            self.balanced.ensure_running()
        self.assertEqual(self.state(), old)
        self.assertIn(old["scope"], self.host.scopes)
        self.assertEqual(len(self.host.launches), 1)

    def test_scope_stop_failure_or_unverified_exit_retains_tracking(self):
        self.fast.ensure_running()
        old = self.state()
        self.host.stop_error = True
        with self.assertRaisesRegex(LlamaServerError, "fixture stop failed"):
            self.balanced.ensure_running()
        self.assertEqual(self.state(), old)
        self.assertEqual(len(self.host.launches), 1)
        self.host.stop_error = False
        self.host.stop_lingers = True
        with self.assertRaisesRegex(LlamaServerError, "stop time budget exhausted"):
            self.fast.stop(timeout_s=0.02, kill_timeout_s=0)
        self.assertEqual(self.state(), old)
        self.assertEqual(self.fast.read_pid(), old["pid"])

    def test_admission_failure_after_verified_stop_leaves_no_active_server(self):
        self.fast.ensure_running()
        old = self.state()
        self.host.admission_error = HardwareGuardError("RAM below reserve")
        with self.assertRaisesRegex(HardwareGuardError, "Previous llama-server stopped.*balanced/medium.*RAM below reserve"):
            self.balanced.ensure_running()
        self.assertEqual(self.host.events[-2], ("stop", old["scope"]))
        self.assertEqual(len(self.host.launches), 1)
        self.assertIsNone(self.fast.read_active_profile())
        self.assertFalse(self.fast.config.state_file.exists())
        self.assertFalse(self.fast.config.pid_file.exists())

    def test_launch_exit_and_timeout_clear_only_after_verified_cleanup(self):
        self.host.exit_code = 7
        with self.assertRaisesRegex(LlamaServerError, r"exited early \(code 7\)"):
            self.fast.ensure_running()
        self.assertFalse(self.fast.config.state_file.exists())
        self.assertEqual(self.host.scopes, {})
        self.host.exit_code = None
        self.host.ready = False
        with self.assertRaisesRegex(LlamaServerError, "Timed out waiting"):
            self.fast.ensure_running(startup_timeout_s=0.01)
        self.assertFalse(self.fast.config.state_file.exists())
        self.assertEqual(self.host.scopes, {})

    def test_spawn_failure_does_not_leave_ready_tracking(self):
        with (
            patch.object(self.host.popen, "side_effect", OSError("fixture spawn error")),
            self.assertRaisesRegex(LlamaServerError, "fixture spawn error"),
        ):
            self.fast.ensure_running()
        self.assertFalse(self.fast.config.state_file.exists())
        self.assertFalse(self.fast.config.pid_file.exists())

    def test_changed_scope_during_stop_does_not_clear_tracking(self):
        self.fast.ensure_running()
        old = self.state()
        job = self.host.scopes[old["scope"]]

        def recycle(args, timeout):
            self.assertEqual(args, ["stop", "--", old["scope"]])
            job.scope = replace(job.scope, invocation_id="replacement")
            return self.host.systemctl(["stop", "--", old["scope"]], timeout)

        self.host.stop_lingers = True
        with (
            patch("tensey.llm_client.systemctl", side_effect=recycle),
            self.assertRaisesRegex(LlamaServerError, "scope changed while verifying stop"),
        ):
            self.balanced.ensure_running()
        self.assertEqual(self.state(), old)
        self.assertEqual(len(self.host.launches), 1)

    def test_concurrent_start_reuses_and_switch_waits_for_active_http_exchange(self):
        spawning, continue_start = Event(), Event()
        request_open, continue_request, switch_entered, switch_done = Event(), Event(), Event(), Event()
        alias = self.client("1.5b")

        def spawn(argv, **kwargs):
            spawning.set()
            self.assertTrue(continue_start.wait(3))
            return self.host.spawn(argv, **kwargs)

        def reply(*_args, **_kwargs):
            request_open.set()
            self.assertTrue(continue_request.wait(3))
            return io.BytesIO(b'{"choices":[{"message":{"content":"old model"}}]}')

        def switch():
            switch_entered.set()
            self.balanced.ensure_running()
            switch_done.set()

        with ThreadPoolExecutor() as executor, patch.object(self.host.popen, "side_effect", spawn):
            first = executor.submit(self.fast.ensure_running)
            self.assertTrue(spawning.wait(3))
            second = executor.submit(alias.ensure_running)
            continue_start.set()
            first.result(3)
            second.result(3)
            self.assertEqual(len(self.host.launches), 1)
            old = self.state()
            with patch("tensey.llm_client._DIRECT_HTTP.open", side_effect=reply) as transport:
                active = executor.submit(self.fast.chat_text, [{"role": "user", "content": "hello"}])
                self.assertTrue(request_open.wait(3))
                pending = executor.submit(switch)
                self.assertTrue(switch_entered.wait(3))
                self.assertFalse(switch_done.wait(0.05))
                self.assertEqual(self.state()["run_id"], old["run_id"])
                continue_request.set()
                self.assertEqual(active.result(3), "old model")
                pending.result(3)
                with self.assertRaisesRegex(LlamaServerError, "managed llama-server changed"):
                    self.fast.chat_text([{"role": "user", "content": "follow-up"}])
                transport.assert_called_once()
            self.assertNotEqual(self.state()["run_id"], old["run_id"])

    def test_switch_between_template_and_tokenize_never_uses_new_model(self):
        self.fast.ensure_running()
        original = self.fast._open_request

        @contextmanager
        def switch_after_template(endpoint, payload, run_id):
            with original(endpoint, payload, run_id) as response:
                yield response
            if endpoint == "/apply-template":
                self.balanced.ensure_running()

        with (
            patch.object(self.fast, "_open_request", switch_after_template),
            patch("tensey.llm_client._DIRECT_HTTP.open", return_value=io.BytesIO(b'{"prompt":"old template"}')) as request,
            self.assertRaisesRegex(LlamaServerError, "managed llama-server changed"),
        ):
            self.fast.chat_input_tokens([{"role": "user", "content": "hello"}])
        request.assert_called_once()
        self.assertTrue(request.call_args.args[0].full_url.endswith("/apply-template"))

    def _ask_with_switch(self, prompt, tool, arguments, *, allow_confirm=False):
        self.fast.ensure_running()
        original = self.state()
        requests = []
        decision = {"action": "call_tool", "tool": tool, "arguments": arguments, "answer": None}
        replies = {
            "apply-template": {"prompt": "fixture template"},
            "tokenize": {"tokens": [1]},
            "completions": {"choices": [{"message": {"content": json.dumps(decision)}}]},
        }

        def respond(request, **_):
            endpoint = request.full_url.rsplit("/", 1)[-1]
            requests.append((endpoint, self.state()["run_id"]))
            return io.BytesIO(json.dumps(replies[endpoint]).encode())

        def on_event(event, payload):
            emit_jsonl(event, payload)
            if event == "tool_end" and payload["tool"] == tool and payload["ok"]:
                pool.submit(self.balanced.ensure_running).result(3)

        with (
            ThreadPoolExecutor() as pool, redirect_stdout(io.StringIO()) as stdout,
            patch("tensey.cli.emit_jsonl", side_effect=on_event),
            patch("tensey.agent.check_hardware", return_value=HEALTHY),
            patch("tensey.llm_client._DIRECT_HTTP.open", side_effect=respond),
        ):
            rc = cmd_ask(self.fast.config, prompt, allow_confirm=allow_confirm, stream="jsonl")
        events = [json.loads(line) for line in stdout.getvalue().splitlines()]
        terminal, = [event for event in events if event["event"] in ("result", "error")]
        self.assertEqual(rc, 1)
        self.assertEqual(terminal["api_version"], "1")
        self.assertEqual(requests, [(path, original["run_id"]) for path in replies])
        self.assertEqual(self.state()["profile"], "balanced/medium")
        return terminal

    def test_agent_switch_retains_only_verified_partial_scan_evidence(self):
        alpha, beta = self.root / "alpha", self.root / "beta"
        for folder in (alpha, beta):
            folder.mkdir()
            (folder / f"{folder.name}.txt").write_text(folder.name)
        terminal = self._ask_with_switch(f'Scan "{alpha}" and "{beta}"', "scan", {"path": str(alpha)})
        self.assertEqual(terminal["event"], "result", terminal)
        self.assertEqual(terminal["termination"]["code"], "SERVER_UNAVAILABLE")
        self.assertEqual(terminal["termination"]["exit_status"], 1)
        self.assertIsNone(terminal["termination"]["server_inference_cancelled"])
        call, = terminal["tool_calls"]
        self.assertEqual((call["tool"], call["output"]["root"], call["error"]), ("scan", str(alpha), None))
        self.assertIn(f'Completed — "{alpha}"', terminal["answer"])
        self.assertIn(f'Pending — "{beta}"', terminal["answer"])
        self.assertNotIn("beta.txt", terminal["answer"])

    def test_agent_switch_reports_confirmed_completed_mutation_in_error(self):
        target, trash = self.root / "move-me", self.root / "fixture-trash"
        target.write_text("temporary fixture")

        def synthetic_trash(*_args, **_kwargs):
            target.rename(trash)

        with (
            patch("tensey.cli._interactive_confirm_trash", return_value=True),
            patch("tensey.safety.shutil.which", return_value="/usr/bin/gio"),
            patch("tensey.safety.subprocess.run", side_effect=synthetic_trash) as gio,
        ):
            terminal = self._ask_with_switch(f"Move {target} to trash", "move_to_trash",
                                             {"paths": [str(target)]}, allow_confirm=True)
        gio.assert_called_once()
        self.assertFalse(target.exists())
        self.assertEqual(trash.read_text(), "temporary fixture")
        self.assertEqual((terminal["event"], terminal["error"]["code"]), ("error", "SERVER_UNAVAILABLE"))
        details = terminal["error"]["details"]
        self.assertEqual(details["confirmed_operations"], [{"tool": "move_to_trash", "paths": [str(target)]}])
        call, = details["tool_calls"]
        self.assertTrue(call["output"]["confirmed"])
        self.assertEqual(call["output"]["trashed"], [str(target)])
        self.assertIsNone(call["error"])
        self.assertNotIn("tool_outcome_unknown", details)

    def test_cli_endpoint_health_and_managed_tracking_are_independent(self):
        self.fast.ensure_running()
        active = self.state()
        other = replace(self.fast.config, port=self.fast.config.port + 1)

        def read_status(config, endpoint_ok, managed):
            with (
                patch.object(LlamaServerClient, "health", RAW_HEALTH),
                patch("tensey.llm_client.urllib.request.urlopen",
                      side_effect=lambda *_args, **_kwargs: io_response(endpoint_ok)) as probe,
                patch("tensey.cli.check_hardware", return_value=HEALTHY),
                patch("tensey.server_runtime.subprocess.run", side_effect=OSError("fixture ELF")),
                redirect_stdout(io.StringIO()) as out,
            ):
                self.assertEqual(cmd_status(config), 0)
                self.assertEqual(cmd_server(config, "status"), 0)
            self.assertEqual([call.args[0].full_url for call in probe.call_args_list], [config.base_url + "/health"] * 2)
            *formatted_status, one_line_server = out.getvalue().splitlines()
            status = json.loads("\n".join(formatted_status))
            server = json.loads(one_line_server)
            pid = active["pid"] if managed else None
            self.assertEqual((status["server_healthy"], status["server_pid"], status["active_profile"]),
                             (endpoint_ok, pid, active["profile"] if managed else None))
            self.assertEqual(server, {"healthy": endpoint_ok, "pid": pid, "url": config.base_url})
            observed = LlamaServerClient(config)
            self.assertEqual(observed.read_pid(), pid)
            self.assertEqual(observed.read_active_state(), active if managed else None)

        def io_response(endpoint_ok):
            if not endpoint_ok:
                raise urllib.error.URLError("fixture endpoint unavailable")
            response = io.BytesIO(b'{"status":"ok"}')
            response.status = 200
            return response

        read_status(self.fast.config, True, True)
        read_status(other, False, True)
        read_status(other, True, True)
        self.host.processes.pop(active["pid"])
        read_status(self.fast.config, True, False)
        self.fast.config.pid_file.unlink()
        self.fast.config.state_file.unlink()
        read_status(self.fast.config, True, False)


class TestProcessObservations(unittest.TestCase):
    def test_socket_inode_proof_and_unhealthy_listener_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "net").mkdir()
            fd = root / "123/fd"
            fd.mkdir(parents=True)
            (fd / "3").symlink_to("socket:[107]")
            tcp = root / "net/tcp"
            tcp.write_text("header\n  0: 0100007F:1F99 00000000:0000 0A 0:0 0:0 0 1000 0 107\n")
            addresses = (ip_address("127.0.0.1"),)
            with patch("tensey.server_runtime.PROC_ROOT", root):
                self.assertEqual(endpoint_at(addresses, 8089, 123), ("http://127.0.0.1:8089", False))
                self.assertEqual(endpoint_at(addresses, 8089, None), (None, True))
                with tcp.open("a") as handle:
                    handle.write("  1: 00000000:1F99 00000000:0000 0A 0:0 0:0 0 1000 0 108\n")
                self.assertEqual(endpoint_at(addresses, 8089, 123), (None, True))

    def test_process_start_time_and_scope_identity_from_synthetic_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "123").mkdir()
            stat = root / "123/stat"
            stat.write_text("123 (name with ) spaces) S 5 " + " ".join(("0",) * 17) + " 42 0")
            with patch("tensey.server_runtime.PROC_ROOT", root):
                self.assertEqual(read_process(123), Process(123, 5, 42))
                stat.unlink()
                self.assertIsNone(read_process(123))
            name = "fixture.scope"
            (root / name).mkdir()
            with (
                patch("tensey.server_runtime.CGROUP_ROOT", root),
                patch("tensey.server_runtime.systemctl") as system,
            ):
                system.return_value.returncode = 0
                system.return_value.stdout = f"LoadState=loaded\nActiveState=active\nControlGroup=/{name}\nInvocationID=abc\n"
                scope = inspect_scope(name, 1.0)
                self.assertEqual(scope.group, root / name)
                self.assertEqual(scope.invocation_id, "abc")
                system.return_value.stdout = "LoadState=not-found\n"
                self.assertIsNone(inspect_scope(name, 1.0))
                system.return_value.stdout = "LoadState=loaded\nActiveState=failed\nControlGroup=\n"
                self.assertIsNone(inspect_scope(name, 1.0))

    def test_ipv6_listener_proof_uses_direct_bracketed_url(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fd = root / "123/fd"
            fd.mkdir(parents=True)
            (fd / "3").symlink_to("socket:[107]")
            (root / "net").mkdir()
            (root / "net/tcp").write_text("header\n")
            (root / "net/tcp6").write_text(
                "header\n  0: 00000000000000000000000001000000:1F99 "
                "00000000000000000000000000000000:0000 0A 0:0 0:0 0 1000 0 107\n"
            )
            with patch("tensey.server_runtime.PROC_ROOT", root):
                self.assertEqual(endpoint_at((ip_address("::1"),), 8089, 123), ("http://[::1]:8089", False))
                self.assertEqual(endpoint_at((ip_address("::1"),), 8089, None), (None, True))

    def test_memory_max_and_zero_swap_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            group = root / "fixture.scope"
            group.mkdir()
            cgroup = root / "cgroup"
            cgroup.write_text("0::/fixture.scope\n")
            (group / "memory.max").write_text("1048576")
            swap = group / "memory.swap.max"
            swap.write_text("0")
            (group / "memory.oom.group").write_text("0")
            with patch("tensey.llm_supervisor.Path", side_effect=lambda path: cgroup if str(path).startswith("/proc/") else root):
                self.assertEqual(memory_cgroup(group.name, 1, 123), group)
                with self.assertRaises(HardwareGuardError):
                    memory_cgroup(group.name, 2, 123)
                swap.write_text("1")
                with self.assertRaises(HardwareGuardError):
                    memory_cgroup(group.name, 1, 123)
