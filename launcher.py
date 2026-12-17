"""PyInstaller frozen desktop entrypoint for 光影智选 · PhotoCull AI."""

from __future__ import annotations

import multiprocessing
import sys


def _fast_pick_folder() -> int | None:
    """Handle --pick-folder immediately without importing FastAPI/Uvicorn."""
    if "--pick-folder" not in sys.argv:
        return None
    idx = sys.argv.index("--pick-folder")
    initial_dir = ""
    if idx + 1 < len(sys.argv) and not sys.argv[idx + 1].startswith("--"):
        initial_dir = sys.argv[idx + 1]
    out_file = None
    if "--pick-folder-out" in sys.argv:
        oidx = sys.argv.index("--pick-folder-out")
        if oidx + 1 < len(sys.argv):
            out_file = sys.argv[oidx + 1]
    from app.folder_picker import run_picker_cli

    return run_picker_cli(initial_dir or None, out_file)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    rc = _fast_pick_folder()
    if rc is not None:
        raise SystemExit(rc)

    from app.main import main

    main(default_open_app=True)
