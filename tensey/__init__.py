"""tensey: Lightweight local Linux shell agent harness."""

from tensey.agent import AgentResult, AgentRunner
from tensey.config import load_config
from tensey.protocol import API_VERSION
from tensey.safety import ExecutionPhase, build_default_registry
from tensey.setup import run_doctor, run_setup

__version__ = "0.1.0"

__all__ = [
    "API_VERSION",
    "AgentResult",
    "AgentRunner",
    "ExecutionPhase",
    "__version__",
    "build_default_registry",
    "load_config",
    "run_doctor",
    "run_setup",
]
