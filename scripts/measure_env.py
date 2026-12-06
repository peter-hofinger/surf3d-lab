"""Measure host hardware, storage guardrails, and read-only reusable caches."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from surf3d.harness import (
    DEFAULT_HDD_BUDGET_GB,
    DEFAULT_MIN_FREE_GB,
    DEFAULT_NVME_BUDGET_GB,
    enforce_disk_headroom,
)
from surf3d.state import atomic_write_text

_GIB_BYTES = float(1024**3)


def _run_cmd(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=10)
        if proc.returncode == 0:
            return proc.stdout.strip()
    except OSError:
        pass
    return ""


def _dir_size_bytes(path: Path, follow_symlinks: bool = False) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    seen_inodes: set[tuple[int, int]] = set()
    stack: list[Path] = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if not follow_symlinks and entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=follow_symlinks):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=follow_symlinks):
                            st = entry.stat(follow_symlinks=follow_symlinks)
                            key = (st.st_dev, st.st_ino)
                            if key not in seen_inodes:
                                seen_inodes.add(key)
                                total += st.st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _read_cpu_info() -> dict[str, str]:
    raw = _run_cmd(["lscpu"])
    info: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    return info


def _read_ram_gib() -> tuple[float, float]:
    total_kb = 0
    avail_kb = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    except OSError:
        pass
    return total_kb / (1024.0 * 1024.0), avail_kb / (1024.0 * 1024.0)


def _read_gpu_lines() -> list[str]:
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    if not out:
        return ["None detected"]
    return [line.strip() for line in out.splitlines() if line.strip()]


def _scan_hf_hub(hf_hub_dir: Path) -> list[tuple[str, float]]:
    if not hf_hub_dir.is_dir():
        return []
    entries: list[tuple[str, float]] = []
    try:
        for child in sorted(hf_hub_dir.iterdir(), key=lambda p: p.name):
            if child.name.startswith("."):
                continue
            if child.is_dir() and (
                child.name.startswith("models--") or child.name.startswith("datasets--")
            ):
                size_gib = _dir_size_bytes(child, follow_symlinks=True) / _GIB_BYTES
                entries.append((child.name, size_gib))
    except OSError:
        return []
    return entries


def _scan_torch_checkpoints(ckpt_dir: Path) -> list[tuple[str, float]]:
    if not ckpt_dir.is_dir():
        return []
    entries: list[tuple[str, float]] = []
    try:
        for child in sorted(ckpt_dir.iterdir(), key=lambda p: p.name):
            if child.is_file():
                entries.append((child.name, child.stat().st_size / _GIB_BYTES))
    except OSError:
        return []
    return entries


def _scan_hdd_top_level(hdd_root: Path) -> list[tuple[str, str]]:
    if not hdd_root.is_dir():
        return []
    items: list[tuple[str, str]] = []
    try:
        for child in sorted(hdd_root.iterdir(), key=lambda p: p.name):
            if child.name == "lost+found":
                continue
            try:
                size_gib = _dir_size_bytes(child) / _GIB_BYTES
                items.append((child.name, f"{size_gib:.2f} GiB"))
            except OSError:
                items.append((child.name, "unreadable"))
    except OSError:
        return []
    return items


def build_environment_markdown(repo_root: Path) -> str:
    """Measure host hardware, storage budgets, and read-only caches into Markdown."""
    now_utc = datetime.now(UTC).isoformat()
    cpu_info = _read_cpu_info()
    cpu_model = cpu_info.get("Model name", platform.processor() or "unknown")
    cpu_threads = cpu_info.get("CPU(s)", str(os.cpu_count() or "unknown"))
    cores_per_socket = cpu_info.get("Core(s) per socket", "unknown")
    ram_total_gib, ram_avail_gib = _read_ram_gib()
    gpu_lines = _read_gpu_lines()

    uv_ver = _run_cmd(["uv", "--version"]) or "unknown"
    git_ver = _run_cmd(["git", "--version"]) or "unknown"
    nvcc_out = _run_cmd(["nvcc", "--version"])
    nvcc_ver = nvcc_out.splitlines()[-1].strip() if nvcc_out else "not installed"

    hdd_root = Path("/mnt/hdd")
    disk_report = enforce_disk_headroom(
        nvme_root=repo_root,
        hdd_root=hdd_root if hdd_root.exists() else None,
        nvme_budget_gb=DEFAULT_NVME_BUDGET_GB,
        hdd_budget_gb=DEFAULT_HDD_BUDGET_GB,
        min_free_gb=DEFAULT_MIN_FREE_GB,
    )

    nvme_fs = shutil.disk_usage(repo_root)
    nvme_fs_total_gib = nvme_fs.total / _GIB_BYTES
    nvme_fs_free_gib = nvme_fs.free / _GIB_BYTES

    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    hf_total_gib = _dir_size_bytes(Path.home() / ".cache" / "huggingface") / _GIB_BYTES
    hf_entries = _scan_hf_hub(hf_hub)

    torch_ckpt = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
    torch_total_gib = _dir_size_bytes(Path.home() / ".cache" / "torch") / _GIB_BYTES
    torch_entries = _scan_torch_checkpoints(torch_ckpt)

    hdd_entries = _scan_hdd_top_level(hdd_root)

    lines: list[str] = [
        "# Host & Environment Audit",
        "",
        f"- **Measured At (UTC):** `{now_utc}`",
        f"- **Repository Root:** `{repo_root}`",
        "",
        "## Compute Hardware",
        "",
        f"- **CPU:** `{cpu_model}` ({cores_per_socket} cores / {cpu_threads} threads)",
        f"- **System RAM:** `{ram_total_gib:.1f} GiB` total (`{ram_avail_gib:.1f} GiB` available)",
    ]
    for idx, gpu in enumerate(gpu_lines):
        lines.append(f"- **GPU {idx}:** `{gpu}`")

    lines.extend(
        [
            "",
            "## Software Toolchain",
            "",
            f"- **OS:** `{platform.platform()}`",
            f"- **Python:** `{sys.version.split()[0]}` (`{sys.executable}`)",
            f"- **uv:** `{uv_ver}`",
            f"- **git:** `{git_ver}`",
            f"- **nvcc:** `{nvcc_ver}`",
            "",
            "## Storage & Guardrails",
            "",
            "| Tier | Path | Footprint | Cap | Filesystem Free | Safety Floor | Status |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
            (
                f"| Local NVMe (Repo) | `{repo_root}` | {disk_report.nvme_used_gb:.3f} GiB | "
                f"<= {DEFAULT_NVME_BUDGET_GB:.0f} GiB | {nvme_fs_free_gib:.1f} / "
                f"{nvme_fs_total_gib:.1f} GiB | >= {DEFAULT_MIN_FREE_GB:.0f} GiB | OK |"
            ),
        ]
    )

    if disk_report.hdd_root is not None and disk_report.hdd_used_gb is not None:
        hdd_fs = shutil.disk_usage(hdd_root)
        hdd_total_gib = hdd_fs.total / _GIB_BYTES
        hdd_free_gib = hdd_fs.free / _GIB_BYTES
        lines.append(
            f"| Bulk HDD | `{hdd_root}` | {disk_report.hdd_used_gb:.3f} GiB | "
            f"<= {DEFAULT_HDD_BUDGET_GB:.0f} GiB | {hdd_free_gib:.1f} / "
            f"{hdd_total_gib:.1f} GiB | >= {DEFAULT_MIN_FREE_GB:.0f} GiB | OK |"
        )
    else:
        lines.append(f"| Bulk HDD | `{hdd_root}` | N/A | <= 1000 GiB | N/A | >= 20 GiB | Absent |")

    lines.extend(
        [
            "",
            "## Read-Only Standard Cache Inventory",
            "",
            "Read-only discovery of standard local/HDD model & dataset caches "
            "(prior experimental logs excluded).",
            "",
            f"### HuggingFace Hub (`{hf_hub}`, total cache `{hf_total_gib:.2f} GiB`)",
            "",
        ]
    )
    if not hf_entries:
        lines.append("_No HuggingFace Hub entries detected._")
    else:
        lines.append("| Cache Entry | Snapshot/Dir Size |")
        lines.append("| --- | ---: |")
        for name, size_gib in hf_entries:
            lines.append(f"| `{name}` | {size_gib:.3f} GiB |")

    lines.extend(
        [
            "",
            f"### PyTorch Checkpoints (`{torch_ckpt}`, total cache `{torch_total_gib:.2f} GiB`)",
            "",
        ]
    )
    if not torch_entries:
        lines.append("_No PyTorch checkpoint files detected._")
    else:
        lines.append("| Checkpoint File | Size |")
        lines.append("| --- | ---: |")
        for name, size_gib in torch_entries:
            lines.append(f"| `{name}` | {size_gib:.3f} GiB |")

    lines.extend(["", f"### Bulk HDD (`{hdd_root}`)", ""])
    if not hdd_entries:
        lines.append("_No user directories present on `/mnt/hdd` yet._")
    else:
        lines.append("| Entry | Size |")
        lines.append("| --- | ---: |")
        for name, size_str in hdd_entries:
            lines.append(f"| `{name}` | {size_str} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Measure environment and atomically update research/environment.md."""
    repo_root = Path(__file__).resolve().parents[1]
    out_path = repo_root / "research" / "environment.md"
    markdown = build_environment_markdown(repo_root)
    atomic_write_text(out_path, markdown)
    print(f"Wrote environment audit to {out_path}")


if __name__ == "__main__":
    main()
