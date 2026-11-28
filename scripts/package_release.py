"""
Package the Phase 04 deliverable set (Week 13: package deliverables).

Collects source, docs, latest metrics, red-team and load-test evidence, and the
Canvas deliverables into dist/TerraModel_Phase04_<date>.zip with a MANIFEST.txt
listing every file and its SHA-256. Data parquet files and model binaries stay out
(they regenerate with `make dl`), so the archive stays small and honest about what
is code versus what is a run artifact.

Usage:
    PYTHONPATH=. python scripts/package_release.py
"""
from __future__ import annotations

import hashlib
import subprocess
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
INCLUDE_DIRS = ["agents", "collectors", "pipeline", "services", "scripts", "experiments", "tests",
                "docs", "docker", "notebooks", ".github"]
INCLUDE_FILES = ["README.md", "SUBMISSIONS.md", "LICENSE", "Makefile", "config.yaml", "requirements.txt",
                 "Dockerfile", "docker-compose.yml", ".dockerignore", ".gitignore"]
EVIDENCE_GLOBS = ["reports/phase03/*_dl_metrics.json", "reports/phase03/agent2_kev_metrics.json",
                  "reports/phase03/consolidated_alerts.json", "reports/phase03/*.png",
                  "reports/phase04/*.json", "reports/phase04/*.png"]
SKIP_SUFFIX = {".pyc", ".db", ".parquet", ".keras", ".joblib"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    dist = REPO / "dist"; dist.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        commit = "nogit"
    out = dist / f"TerraModel_Phase04_{stamp}_{commit}.zip"

    files: list[Path] = []
    for d in INCLUDE_DIRS:
        for p in (REPO / d).rglob("*"):
            if p.is_file() and p.suffix not in SKIP_SUFFIX and "__pycache__" not in p.parts:
                files.append(p)
    files += [REPO / f for f in INCLUDE_FILES if (REPO / f).exists()]
    for g in EVIDENCE_GLOBS:
        files += list(REPO.glob(g))
    files = sorted(set(files))

    manifest = [f"TerraModel Phase 04 release  commit={commit}  built={time.strftime('%Y-%m-%d %H:%M:%S')}",
                f"Team TerraModel: Robert B. Thompson, Cesar Noriega", f"{len(files)} files", ""]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            rel = p.relative_to(REPO)
            z.write(p, f"TerraModel_WarehouseCyberSec/{rel}")
            manifest.append(f"{sha256(p)}  {rel}")
        z.writestr("TerraModel_WarehouseCyberSec/MANIFEST.txt", "\n".join(manifest) + "\n")
    print(f"[package] {len(files)} files -> {out.relative_to(REPO)}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
