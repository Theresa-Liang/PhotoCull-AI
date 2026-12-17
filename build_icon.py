"""Generate studio-grade darkroom/aperture .ico files for EXE & web favicon."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw


def generate_icons(root_dir: Path) -> None:
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded dark obsidian tile
    draw.rounded_rectangle([8, 8, size - 8, size - 8], radius=54, fill=(18, 22, 29, 255), outline=(48, 56, 72, 255), width=4)

    cx, cy = size // 2, size // 2
    # Outer gold lens ring
    r_outer = 84
    draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], outline=(245, 158, 11, 255), width=10)

    # Subtle inner aperture ring
    r_mid = 62
    draw.ellipse([cx - r_mid, cy - r_mid, cx + r_mid, cy + r_mid], fill=(28, 34, 46, 255), outline=(72, 86, 110, 255), width=3)

    # 6-blade geometric aperture lines
    for i in range(6):
        ang = math.radians(i * 60 + 15)
        x1 = cx + math.cos(ang) * 24
        y1 = cy + math.sin(ang) * 24
        x2 = cx + math.cos(ang + 0.65) * 60
        y2 = cy + math.sin(ang + 0.65) * 60
        draw.line([x1, y1, x2, y2], fill=(245, 158, 11, 220), width=5)

    # Center sparkling focus point
    r_core = 18
    draw.ellipse([cx - r_core, cy - r_core, cx + r_core, cy + r_core], fill=(245, 158, 11, 255))
    draw.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=(255, 248, 225, 255))

    assets_ico = root_dir / "assets" / "icon.ico"
    web_ico = root_dir / "web" / "favicon.ico"
    assets_ico.parent.mkdir(parents=True, exist_ok=True)
    web_ico.parent.mkdir(parents=True, exist_ok=True)

    ico_sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    img.save(assets_ico, format="ICO", sizes=ico_sizes)
    img.save(web_ico, format="ICO", sizes=[(48, 48), (32, 32), (16, 16)])
    print(f"Generated {assets_ico} and {web_ico}")


if __name__ == "__main__":
    generate_icons(Path(__file__).resolve().parent)
