"""Offline process, cgroup and socket fixtures for llama-server lifecycle tests."""

import json
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tensey.hardware import HardwareGuardError
from tensey.server_runtime import Process, Scope


SYNTHETIC_ELF = b"\x7fELF" + bytes(60)
SYNTHETIC_GGUF = struct.pack("<4sIQQ", b"GGUF", 3, 1, 0) + bytes(64)


class ServerHost:
    def __init__(self, test, root):
        self.test = test
        self.root = root
        self.proc_root = root / "proc"
        self.processes = {}
        self.scopes = {}
        self.events = []
        self.launches = []
        self.foreign = set()
        self.extra_members = set()
        self.ready = True
        self.stop_error = False
        self.stop_lingers = False
        self.exit_code = None
        self.admission_error = None
        self.verified_memory = []
        for name, handler in (
            ("read_process", self.processes.get),
            ("process_group", self.process_group),
            ("has_supervisor", self.supervisor_matches),
            ("inspect_scope", self.inspect_scope),
            ("systemctl", self.systemctl),
            ("endpoint_at", self.endpoint_at),
            ("memory_cgroup", self.memory_cgroup),
            ("require_memory", self.require_memory),
            ("boot_id", lambda: "test-boot"),
        ):
            test.enterContext(patch(f"tensey.llm_client.{name}", side_effect=handler))
        test.enterContext(patch("tensey.llm_client.PROC_ROOT", self.proc_root))
        self.popen = test.enterContext(patch("tensey.llm_client.subprocess.Popen", side_effect=self.spawn))
        self.health = test.enterContext(patch("tensey.llm_client.LlamaServerClient.health", side_effect=lambda *a: self.ready))

    def spawn(self, argv, **_):
        self.events.append("launch")
        self.launches.append(argv)
        offset = argv.index("tensey.llm_supervisor") + 1
        scope, pid_file, failure_file, run_id, limit, reserve = argv[offset:offset + 6]
        executable = argv[offset + 6]
        child = Process(1000 + 2 * len(self.launches), 1001 + 2 * len(self.launches), 10 + len(self.launches))
        parent = Process(child.parent, 900, child.start_ticks - 1)
        group = self.root / scope
        group.mkdir()
        (group / "cgroup.procs").write_text(f"{parent.pid}\n{child.pid}\n")
        info = group.stat()
        self.scopes[scope] = SimpleNamespace(
            scope=Scope(scope, group, run_id, (info.st_dev, info.st_ino)), parent=parent, child=child,
            pid_file=pid_file, failure_file=failure_file, limit=int(limit), run_id=run_id,
            host=argv[argv.index("--host") + 1], port=int(argv[argv.index("--port") + 1]),
        )
        self.processes.update({process.pid: process for process in (parent, child)})
        proc_dir = self.proc_root / str(child.pid)
        proc_dir.mkdir(parents=True)
        handle = self.test.enterContext(Path(executable).open("rb"))
        (proc_dir / "exe").symlink_to(f"/proc/self/fd/{handle.fileno()}")
        Path(pid_file).write_text(str(child.pid))
        launcher = Mock()
        launcher.poll.return_value = self.exit_code
        return launcher

    def inspect_scope(self, name, _):
        if name in self.extra_members:
            return Scope(name, self.root / name, "orphan", (0, 0))
        return self.scopes[name].scope if name in self.scopes else None

    def process_group(self, pid):
        for job in self.scopes.values():
            if pid in (job.parent.pid, job.child.pid):
                return job.scope.group
        return None

    def supervisor_matches(self, parent, name, pid_file, failure_file, run_id):
        job = self.scopes[name]
        return (parent, str(pid_file), str(failure_file), run_id) == (job.parent, job.pid_file, job.failure_file, job.run_id)

    def endpoint_at(self, addresses, port, owner):
        if port in self.foreign:
            return None, True
        for job in self.scopes.values():
            if port == job.port and job.host in {str(address) for address in addresses}:
                return (f"http://{job.host}:{job.port}", False) if job.child.pid == owner else (None, True)
        return None, False

    def require_memory(self, reserve, limit):
        self.events.append(("admit", reserve, limit))
        if self.admission_error is not None:
            raise self.admission_error

    def memory_cgroup(self, scope, limit, pid):
        self.verified_memory.append((scope, limit, pid))
        job = self.scopes[scope]
        if job.limit != limit or job.child.pid != pid:
            raise HardwareGuardError("Incorrect fixture cgroup limits.")
        return job.scope.group

    def systemctl(self, args, _):
        if args[0] == "list-units":
            return SimpleNamespace(returncode=0, stdout="\n".join((*self.scopes, *self.extra_members)), stderr="")
        assert args[:2] == ["stop", "--"], args
        name = args[2]
        self.events.append(("stop", name))
        if self.stop_error:
            return SimpleNamespace(returncode=1, stdout="", stderr="fixture stop failed")
        if not self.stop_lingers:
            job = self.scopes.pop(name)
            for process in (job.parent, job.child):
                self.processes.pop(process.pid, None)
            (job.scope.group / "cgroup.procs").unlink()
            job.scope.group.rmdir()
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def as_legacy(self, client):
        state = json.loads(client.config.state_file.read_text())
        job = self.scopes.pop(state["scope"])
        legacy = f"{client._scope_prefix}.scope"
        group = job.scope.group.rename(self.root / legacy)
        job.scope = Scope(legacy, group, job.scope.invocation_id, job.scope.inode)
        self.scopes[legacy] = job
        keys = ("run_id", "profile", "memory_max_mb", "reserve_mb", "model_path", "ctx_size", "threads", "parallel", "model_args")
        client.config.state_file.write_text(json.dumps({key: state[key] for key in keys}))
        return legacy
