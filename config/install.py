#!/usr/bin/env python3
"""Boardroom config-system installer.

Copies every file from this package (the src/ tree next to this script)
into your Boardroom project. Anything that would be REPLACED is backed up
first to <project>\\backup_before_config\\<timestamp>\\ — nothing is lost.

Usage:
    install.bat                          (double-click, uses the default path)
    install.bat "D:\\path\\to\\boardroom" (custom path)
    python install.py [path-to-project]  (same, from a terminal)

You can also drag your boardroom project folder onto install.bat.
"""

from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

# Default project location — edit this line if your project lives elsewhere.
DEFAULT_PROJECT = Path(r"C:\Users\Alex\Desktop\Chess\boardroom")

PACKAGE_ROOT = Path(__file__).resolve().parent
SRC = PACKAGE_ROOT / "src"


def resolve_project() -> Path:
    """Project path: command-line argument > default > ask the user."""
    if len(sys.argv) > 1 and sys.argv[1].strip():
        return Path(sys.argv[1].strip().strip('"'))
    if (DEFAULT_PROJECT / "package.json").is_file():
        return DEFAULT_PROJECT
    print(f"Default project path not found: {DEFAULT_PROJECT}")
    answer = input("Drag your boardroom project folder here and press Enter: ")
    return Path(answer.strip().strip('"'))


def looks_like_boardroom(project: Path) -> list[str]:
    """Return a list of problems (empty list = looks good)."""
    problems = []
    if not project.is_dir():
        problems.append(f"folder does not exist: {project}")
        return problems
    if not (project / "package.json").is_file():
        problems.append("no package.json — this doesn't look like the boardroom project root")
    if not (project / "src").is_dir():
        problems.append("no src/ folder")
    if not (project / "src" / "screens").is_dir():
        problems.append("no src/screens/ folder")
    return problems


def main() -> int:
    print("Boardroom config-system installer")
    print("=" * 40)

    project = resolve_project()
    problems = looks_like_boardroom(project)
    if problems:
        print("\n[X] Aborted — target doesn't look right:")
        for p in problems:
            print(f"    - {p}")
        print("\nNo files were touched. Run again with the correct project folder.")
        return 1

    if not SRC.is_dir():
        print(f"\n[X] Aborted — package src/ not found next to this script: {SRC}")
        print("Make sure install.py sits inside the downloaded config folder.")
        return 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_root = project / "backup_before_config" / timestamp

    copied: list[Path] = []
    backed_up: list[Path] = []
    identical: list[Path] = []

    for src_file in sorted(SRC.rglob("*")):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(PACKAGE_ROOT)
        dest = project / rel

        if dest.exists():
            if dest.read_bytes() == src_file.read_bytes():
                identical.append(rel)
                continue
            backup = backup_root / rel
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, backup)
            backed_up.append(rel)

        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dest)
        copied.append(rel)

    print(f"\nProject:  {project}")
    print(f"\n[OK] Installed {len(copied)} file(s):")
    for rel in copied:
        print(f"     + {rel}")
    if identical:
        print(f"\n[=] {len(identical)} already up to date (skipped):")
        for rel in identical:
            print(f"     = {rel}")
    if backed_up:
        print(f"\n[!] {len(backed_up)} existing file(s) backed up before replacing:")
        for rel in backed_up:
            print(f"     ! {rel}")
        print(f"     Backups: {backup_root}")
        print("     Undo:    copy them back over src\\ (or: git checkout .)")

    print("\nNext steps (see README.md):")
    print("  1. Step 2 — wire enginesConfig into src/lib/engine.ts + maia.ts")
    print("  2. npm run dev  ->  gold slider button, bottom-right (dev only)")
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
