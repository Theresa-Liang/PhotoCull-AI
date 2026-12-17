# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
import site
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "models" / "face_landmarker.task"), "models"),
    (str(ROOT / "models" / "mobilenet_v3_small.tflite"), "models"),
    (str(ROOT / "web"), "web"),
    (str(ROOT / "assets" / "icon.ico"), "assets"),
]
binaries = []
hiddenimports = [
    "tkinter",
    "tkinter.filedialog",
    "exifread",
    "send2trash",
    "pillow_heif",
    "rawpy",
    "anyio",
    "anyio._backends",
    "anyio._backends._asyncio",
    "h11",
    "httptools",
    "websockets",
    "email.mime.multipart",
    "email.mime.text",
]

for pkg in ("mediapipe", "rawpy", "pillow_heif", "cv2"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

for subpkg in ("app", "uvicorn", "fastapi", "starlette", "pydantic"):
    hiddenimports += collect_submodules(subpkg)

# Ensure top-level delvewheel/cffi binaries used by pillow_heif sit in _internal root
for sp in site.getsitepackages():
    sp_path = Path(sp)
    if not sp_path.exists():
        continue
    for pat in (
        "_pillow_heif*.pyd",
        "_cffi_backend*.pyd",
        "libheif*.dll",
        "libde255*.dll",
        "libx265*.dll",
        "libgcc_s_seh*.dll",
        "libstdc++*.dll",
        "libwinpthread*.dll",
    ):
        for f in sp_path.glob(pat):
            binaries.append((str(f), "."))

# Bundle VC++ runtime DLLs if present so fresh Windows PCs need zero prerequisites
for sys_dll in (
    Path(r"C:\Windows\System32\vcruntime140.dll"),
    Path(r"C:\Windows\System32\vcruntime140_1.dll"),
    Path(r"C:\Windows\System32\msvcp140.dll"),
):
    if sys_dll.exists():
        binaries.append((str(sys_dll), "."))

block_cipher = None

a = Analysis(
    [str(ROOT / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=list(dict.fromkeys(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["pytest", "_pytest", "IPython", "jupyter"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="光影智选",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "assets" / "icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="光影智选",
)
