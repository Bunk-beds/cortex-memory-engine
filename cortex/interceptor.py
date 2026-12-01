"""
Sub-Millisecond Pre-Flight Hazard Guardrail for Cortex.
High-speed static analysis interceptor to catch dangerous commands before terminal execution.
"""

import re
import time
from typing import Any, Dict, List, Optional, Tuple

BLOCKED_PATTERNS: List[Tuple[str, str, str]] = [
    (
        r"\brm\s+-(?:r[fF]|f[rR]|rf|fr)\s+/(?:\s|$)",
        "Catastrophic root filesystem deletion (rm -rf /)",
        "Never execute root-level recursive forced deletion.",
    ),
    (
        r"\brm\s+-(?:r[fF]|f[rR]|rf|fr)\s+(?:~|\$HOME)(?:\s|$)",
        "Catastrophic home directory deletion (rm -rf ~)",
        "Specify target subdirectory instead of destroying entire user home.",
    ),
    (
        r"\brm\s+-(?:r[fF]|f[rR]|rf|fr)\s+\*(?:\s|$)",
        "Unbounded wildcard forced recursive deletion (rm -rf *)",
        "Specify explicit folder paths rather than bare asterisks in root/current dir.",
    ),
    (
        r"\bchmod\s+(?:-R\s+)?777\s+(?:/|/etc|/var|~)(?:\s|$)",
        "Insecure global recursive 777 permission escalation",
        "Use least-privilege permissions (e.g. 755 for dirs, 644 for files).",
    ),
    (
        r"\b(?:dd\s+if=.*?\s+of=/dev/sd[a-z]|mkfs\.(?:ext[2-4]|xfs|btrfs)\s+/dev/sd[a-z])",
        "Direct block device raw overwrite / disk formatting",
        "Targeted drive formatting blocked by pre-flight guardrail.",
    ),
    (
        r"\bgit\s+push\s+(?:--force|-f)\s+(?:origin\s+)?(?:main|master)\b",
        "Forced push to production main/master branch",
        "Avoid force pushing to trunk branches; use feature branch PRs.",
    ),
    (
        r"\b(?:curl|wget)\s+[^|]+\|\s*(?:sudo\s+)?(?:bash|sh|zsh)\b",
        "Unchecked remote script piping into shell",
        "Download script, inspect contents, and execute explicitly.",
    ),
    (
        r"\b(?:pct|qm)\s+destroy\s+\d+",
        "Direct Proxmox VM/LXC destruction command",
        "Verify container ID and back up configurations before destroying compute nodes.",
    ),
]

WARNING_PATTERNS: List[Tuple[str, str, str]] = [
    (
        r"\bdocker\s+run\s+(?!.*--runtime=nvidia).*--gpus\s+all\b",
        "GPU container missing --runtime=nvidia on cgroup v2",
        "Add --runtime=nvidia alongside --gpus all to avoid NVML init failures.",
    ),
    (
        r"\bgit\s+reset\s+--hard\b",
        "Unsaved working directory discard (git reset --hard)",
        "Ensure dirty changes are stashed (git stash) before hard reset.",
    ),
]


class HazardInterceptor:
    def __init__(self, search_engine=None):
        self.search_engine = search_engine

    def audit_command(self, command: str) -> Dict[str, Any]:
        """
        Audit a command in <1ms against high-hazard patterns.
        """
        start_time = time.perf_counter_ns()
        cmd = command.strip()

        # 1. Check Blocked Patterns
        for pattern, reason, rec in BLOCKED_PATTERNS:
            if re.search(pattern, cmd, re.IGNORECASE):
                elapsed_ms = (time.perf_counter_ns() - start_time) / 1_000_000
                return {
                    "safe": False,
                    "hazard_level": "blocked",
                    "reason": reason,
                    "recommendation": rec,
                    "latency_ms": round(elapsed_ms, 3),
                }

        # 2. Check Warning Patterns
        for pattern, reason, rec in WARNING_PATTERNS:
            if re.search(pattern, cmd, re.IGNORECASE):
                elapsed_ms = (time.perf_counter_ns() - start_time) / 1_000_000
                return {
                    "safe": True,
                    "hazard_level": "warning",
                    "reason": reason,
                    "recommendation": rec,
                    "latency_ms": round(elapsed_ms, 3),
                }

        elapsed_ms = (time.perf_counter_ns() - start_time) / 1_000_000
        return {
            "safe": True,
            "hazard_level": "safe",
            "reason": "Command passed static hazard verification.",
            "recommendation": None,
            "latency_ms": round(elapsed_ms, 3),
        }
