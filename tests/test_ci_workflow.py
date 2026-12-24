"""Rules the workflows must keep: the "All green" gate, job timeouts, one pinned uv."""

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
CI = WORKFLOWS / "ci.yml"


def test_all_green_needs_every_other_job():
    # It is the required check, so it must wait for every job.
    jobs = yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"]
    gate = jobs["all-green"]
    assert gate["name"] == "All green"
    assert gate["if"] == "always()"
    assert sorted(gate["needs"]) == sorted(j for j in jobs if j != "all-green")


def test_every_job_has_a_timeout():
    # A hung step (apt-get once sat for 54 minutes) otherwise holds a job for the
    # 6 h default and blocks the required check.
    jobs = yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"]
    missing = [name for name, job in jobs.items() if "timeout-minutes" not in job]
    assert not missing, f"jobs without timeout-minutes: {missing}"


def test_installers_and_workflows_pin_the_same_uv():
    # Unpinned, a new uv release (0.14.0) turned main red without any change here.
    pins = {}
    for name in ("install.sh", "install.ps1"):
        text = (ROOT / name).read_text(encoding="utf-8")
        pins[name] = re.findall(r"astral\.sh/uv/(?:([\d.]+)/)?install\.", text)
        assert pins[name], f"{name} does not download uv"
    for path in WORKFLOWS.glob("*.yml"):
        jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
        for job, spec in jobs.items():
            for step in spec.get("steps", []):
                if step.get("uses", "").startswith("astral-sh/setup-uv@"):
                    version = step.get("with", {}).get("version", "")
                    pins.setdefault(f"{path.name}: {job}", []).append(version)
    versions = {v for found in pins.values() for v in found}
    assert len(versions) == 1 and re.fullmatch(r"\d+\.\d+\.\d+", *versions), pins
