"""Assemble release/光影智选/ and release/光影智选-Windows便携独立版.zip after PyInstaller build."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path


GUIDE_TEXT = """============================================================
  光影智选 · PhotoCull AI (Windows 独立免安装版)
============================================================

【如何在新电脑使用】
1. 将整个「光影智选」文件夹拷贝到任意 Windows 10 / 11 (64位) 电脑的硬盘或桌面
   （不要单独把 光影智选.exe 拖出文件夹，需与 _internal 文件夹放在一起）。
2. 双击运行「光影智选.exe」即可打开软件，无需安装 Python 或任何环境，
   支持 100% 断网离线运行。

【核心工作流】
1. 点击「浏览选择文件夹」，选中活动/婚礼照片目录。
2. 软件秒级读取 RAW（ARW / CR3 / CR2 / NEF / RAF / DNG）与 JPG / HEIC 预览，
   自动将连拍相似照片聚为一组，识别闭眼、半睁与眼部失焦糊片，
   默认每组挑出最佳 2-3 张。
3. 淘汰照片及同名配对的 RAW / JPG / XMP 会先安全移动至当前照片目录下的
   「_待删除」文件夹（支持一键还原），确认无误后再移入系统回收站释放空间。

【高频快捷键】
- P / 1      : 保留当前照片（并锁定）
- X / 0      : 淘汰当前照片（并锁定）
- ← / →      : 切换上一张 / 下一张照片
- ↑ / ↓      : 切换上一组 / 下一组连拍
- Space      : 大图 100% / 200% 检视
- C          : 同组多图并排同步放大对比
- A          : 按 AI 推荐重选当前组
- Ctrl + Z   : 撤销上一次保留/淘汰操作

【关于数据与隐私】
- 所有照片解析与 AI 评分均在本机离线完成，不会上传任何照片。
- 扫描缓存与缩略图存放在本机 %LOCALAPPDATA%\\PhotoCullAI\\cache，
  不会在您的照片原目录留下多余缓存文件。
"""


def assemble_release(root_dir: Path) -> tuple[Path, Path]:
    dist_dir = root_dir / "dist" / "光影智选"
    if not (dist_dir / "光影智选.exe").exists():
        raise FileNotFoundError(f"未找到 PyInstaller 构建产物: {dist_dir}")

    release_root = root_dir / "release"
    release_app = release_root / "光影智选"
    zip_path = release_root / "光影智选-Windows便携独立版.zip"

    if release_app.exists():
        shutil.rmtree(release_app)
    release_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(dist_dir, release_app)
    (release_app / "使用说明.txt").write_text(GUIDE_TEXT, encoding="utf-8")

    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(release_app.rglob("*")):
            if file_path.is_file():
                arcname = Path("光影智选") / file_path.relative_to(release_app)
                zf.write(file_path, arcname.as_posix())

    return release_app, zip_path


if __name__ == "__main__":
    app_dir, zpath = assemble_release(Path(__file__).resolve().parent)
    size_mb = zpath.stat().st_size / (1024 * 1024)
    print(f"Release folder: {app_dir}")
    print(f"Release zip   : {zpath} ({size_mb:.1f} MB)")
