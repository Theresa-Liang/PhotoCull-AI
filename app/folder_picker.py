"""Native Windows folder picker isolated in a subprocess to avoid thread/GUI deadlocks."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import uuid
from pathlib import Path


def run_picker_cli(initial_dir: str | None = None, out_file: str | None = None) -> int:
    """Run the Tkinter folder dialog in the current process and write the chosen path."""
    import tkinter as tk
    from tkinter import filedialog

    init = initial_dir if initial_dir and Path(initial_dir).exists() else None
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    root.update()
    folder = filedialog.askdirectory(
        parent=root,
        initialdir=init,
        title="选择需要筛选的照片文件夹",
        mustexist=True,
    )
    root.destroy()

    if folder:
        resolved = str(Path(folder).resolve())
        if out_file:
            Path(out_file).write_text(resolved, encoding="utf-8")
        else:
            sys.stdout.write(resolved)
    return 0


def _powershell_fallback_picker() -> str | None:
    """Fallback Windows Shell folder picker if Tkinter fails."""
    ps_script = (
        "$shell = New-Object -ComObject Shell.Application; "
        "$f = $shell.BrowseForFolder(0, '选择需要筛选的照片文件夹', 0x50); "
        "if ($f) { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Write-Output $f.Self.Path }"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        chosen = proc.stdout.strip()
        if chosen and Path(chosen).exists():
            return str(Path(chosen).resolve())
    except Exception:
        pass
    return None


def pick_folder_dialog(initial_dir: str | None = None) -> str | None:
    """Open native Windows folder selection dialog and return chosen path or None."""
    init = ""
    if initial_dir and Path(initial_dir).exists():
        init = str(Path(initial_dir).resolve())

    out_path = Path(tempfile.gettempdir()) / f"photocull_pick_{uuid.uuid4().hex[:10]}.txt"
    try:
        if getattr(sys, "frozen", False):
            cmd = [
                sys.executable,
                "--pick-folder",
                init,
                "--pick-folder-out",
                str(out_path),
            ]
        else:
            cmd = [
                sys.executable,
                "-m",
                "app.folder_picker",
                init,
                str(out_path),
            ]

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if out_path.exists():
            chosen = out_path.read_text(encoding="utf-8").strip()
            if chosen and Path(chosen).exists():
                return str(Path(chosen).resolve())
            return None
        if proc.returncode == 0:
            return None
    except Exception:
        pass
    finally:
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass

    return _powershell_fallback_picker()


if __name__ == "__main__":
    arg_init = sys.argv[1] if len(sys.argv) > 1 else None
    arg_out = sys.argv[2] if len(sys.argv) > 2 else None
    raise SystemExit(run_picker_cli(arg_init, arg_out))
