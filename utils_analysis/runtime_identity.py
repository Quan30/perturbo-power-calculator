"""Which code actually ran: the PerTurbo package behind a Python interpreter or a CLI, and the calculator's own commit
(Luca's checklist, point 3: record the code that executed, not the version written in the input fit).

Standard library only, so the cluster scripts can call it directly:

    python -I utils_analysis/runtime_identity.py --python <env>/bin/python --cli <env>/bin/perturbo --out runtime.json

Identities are dicts: {"version", "commit", "location", "python"} for a package (plus "archive", "archive_sha256" when
it was installed from a wheel rather than Git); a CLI adds {"executable"}; the
calculator is {"commit", "dirty", "root"}. ``check_versions`` refuses a run in which the input fit, the simulator and
the inference CLI are different PerTurbo releases or commits, unless an explicit, recorded reason is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_PROBE = r"""
import importlib.metadata as m, importlib.util, json, pathlib, sys
out = {"python": sys.executable, "version": None, "commit": None, "location": None}
try:
    d = m.distribution("perturbo")
    out["version"] = d.version
    url = json.loads(d.read_text("direct_url.json") or "{}")
    out["commit"] = (url.get("vcs_info") or {}).get("commit_id")
    if url.get("archive_info"):                         # installed from a wheel or archive: its file and checksum
        out["archive"] = url.get("url")
        out["archive_sha256"] = (url["archive_info"].get("hashes") or {}).get("sha256")
    spec = importlib.util.find_spec("perturbo")          # locate without importing (importing loads JAX/torch: slow)
    out["location"] = str(pathlib.Path(list(spec.submodule_search_locations)[0]).resolve())
except Exception as e:
    out["error"] = f"{type(e).__name__}: {e}"
print(json.dumps(out))
"""


class VersionMismatch(RuntimeError):
    """The fit, simulator and CLI are not the same PerTurbo, and no reason was given."""


def python_package(python: str | Path = sys.executable) -> dict:
    """PerTurbo version, Git commit (from the install's direct_url.json) and location as seen by ``python``."""
    result = subprocess.run([str(python), "-I", "-c", _PROBE], capture_output=True, text=True, timeout=600)
    if result.returncode:
        return {"python": str(python), "version": None, "commit": None, "location": None, "error": result.stderr.strip()[-500:]}
    return json.loads(result.stdout.strip().splitlines()[-1])


def cli_identity(cli: str | Path) -> dict:
    """The PerTurbo package a CLI runs: resolve the executable, read its interpreter from the shebang, probe that."""
    exe = shutil.which(str(cli)) or (str(cli) if Path(cli).is_file() else None)
    if exe is None:
        return {"executable": str(cli), "python": None, "version": None, "commit": None, "location": None,
                "error": "CLI not found"}
    exe = str(Path(exe).resolve())
    first = Path(exe).read_bytes()[:400].split(b"\n", 1)[0].decode(errors="replace")
    python = first[2:].strip().split()[0] if first.startswith("#!") else None
    if python is None or python.endswith("env"):          # "#!/usr/bin/env python": the python found on PATH
        python = shutil.which(first.split()[-1]) if python else None
    ident = python_package(python) if python else {"python": None, "version": None, "commit": None, "location": None,
                                                   "error": "no interpreter in the shebang"}
    return {"executable": exe, **ident}


def calculator_identity(root: str | Path = ROOT) -> dict:
    """The calculator's Git commit and whether the working tree has uncommitted changes (None outside a checkout)."""
    def git(*args: str) -> str | None:
        r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"root": str(root), "commit": commit, "dirty": None if status is None else bool(status)}


def file_sha256(path: str | Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _same(a: dict, b: dict) -> bool:
    """Same version, and the same commit (or wheel checksum) wherever both sides record one."""
    if a.get("version") is None or b.get("version") is None or a["version"] != b["version"]:
        return False
    if a.get("commit") and b.get("commit"):
        return a["commit"] == b["commit"]
    if a.get("archive_sha256") and b.get("archive_sha256"):
        return a["archive_sha256"] == b["archive_sha256"]
    return True


def check_versions(fit: dict, simulator: dict, cli: dict, allow_mismatch: str | None = None) -> dict:
    """Compare the input fit, the simulator and the CLI. Returns {"consistent", "differences", "allowed_because"}.

    Raises VersionMismatch when they differ (or a version is unknown) unless ``allow_mismatch`` gives the reason, which
    is then part of the record. The fit carries a version (and a commit when recorded); runtimes carry both."""
    parts = {"fit": fit, "simulator": simulator, "cli": cli}
    differences = []
    for name, ident in parts.items():
        if not ident.get("version"):
            differences.append(f"{name}: version unknown ({ident.get('error', 'not recorded')})")
    pairs = (("simulator", "cli"), ("fit", "simulator"), ("fit", "cli"))
    for a, b in pairs:
        if parts[a].get("version") and parts[b].get("version") and not _same(parts[a], parts[b]):
            ident = lambda d: d.get("commit") or (f"wheel {d['archive_sha256'][:12]}" if d.get("archive_sha256") else "commit not recorded")
            differences.append(f"{a} {parts[a]['version']} ({ident(parts[a])}) != {b} {parts[b]['version']} ({ident(parts[b])})")
    if differences and not allow_mismatch:
        raise VersionMismatch("PerTurbo versions differ: " + "; ".join(differences)
                              + ". Use the same PerTurbo for simulation and inference (and ideally the fit), or pass "
                                "--allow-version-mismatch '<reason>' to record why this is acceptable.")
    return {"consistent": not differences, "differences": differences, "allowed_because": allow_mismatch if differences else None}


def describe(fit: dict, simulator: dict, cli: dict) -> str:
    """One line for the app: each part with its own version and commit."""
    def one(name: str, d: dict) -> str:
        c, w = d.get("commit"), d.get("archive_sha256")
        return f"{name} PerTurbo {d.get('version') or 'unknown'}" + (f" ({c[:7]})" if c else f" (wheel {w[:7]})" if w else "")
    return "; ".join([one("fit", fit), one("simulator", simulator), one("CLI", cli)])


def log_line_matches(log: str | Path, cli: dict) -> bool:
    """Does a PerTurbo log's first line ("[perturbo] perturbo <version> running from <dir>") name the identified CLI
    package (same version, same resolved package folder)?"""
    import re
    lines = Path(log).read_text(errors="replace").splitlines()[:1]
    m = re.search(r"perturbo (\S+) running from (.+?)\s*$", lines[0]) if lines else None
    if m is None or not cli.get("version") or m.group(1) != cli["version"]:
        return False
    return cli.get("location") is None or Path(m.group(2)).resolve() == Path(cli["location"]).resolve()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--python", default=sys.executable, help="interpreter whose perturbo package simulates")
    p.add_argument("--cli", default=None, help="the PerTurbo CLI that analyses")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", type=Path, default=None, help="an earlier runtime.json: exit 4 if PerTurbo differs")
    a = p.parse_args()
    record = {"simulator": python_package(a.python), "cli": cli_identity(a.cli) if a.cli else None,
              "calculator": calculator_identity()}
    a.out.write_text(json.dumps(record, indent=1))
    print(json.dumps(record))
    if a.compare is not None:
        before = json.loads(a.compare.read_text())
        for part in ("simulator", "cli"):
            if before.get(part) and record.get(part) and not _same(before[part], record[part]):
                print(f"FATAL: {part} PerTurbo changed since {a.compare}: {before[part]} -> {record[part]}", file=sys.stderr)
                sys.exit(4)


if __name__ == "__main__":
    main()
