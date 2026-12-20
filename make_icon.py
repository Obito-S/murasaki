"""Generate a sleek neon holographic icon (assets/airspell.ico) for AirSpell."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent / "assets" / "airspell.ico"
OUT.parent.mkdir(parents=True, exist_ok=True)


def round_line(draw: ImageDraw.ImageDraw, p0, p1, color, width: int):
    draw.line([p0, p1], fill=color, width=width)
    r = width / 2.0
    for px, py in (p0, p1):
        draw.ellipse([px - r, py - r, px + r, py + r], fill=color)


def make_icon(size: int = 512) -> Image.Image:
    # Draw at 2x for buttery anti-aliasing, then downsample to 512.
    s = size * 2
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d0 = ImageDraw.Draw(img)
    pad = 44
    rad = 220
    d0.rounded_rectangle([pad, pad, s - pad, s - pad], radius=rad, fill=(7, 13, 26, 255))

    # Ambient cyan + emerald nebula glow
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([210, 175, 814, 825], fill=(26, 198, 255, 76))
    gd.ellipse([380, 260, 790, 670], fill=(52, 211, 153, 46))
    glow = glow.filter(ImageFilter.GaussianBlur(105))
    img = Image.alpha_composite(img, glow)

    # Outer cyan stroke glow
    apex = (512, 224)
    left_foot = (292, 764)
    right_foot = (732, 764)
    bar_l = (368, 594)
    bar_r = (656, 594)
    segs = [(left_foot, apex), (apex, right_foot), (bar_l, bar_r)]

    sg = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sg)
    for a, b in segs:
        round_line(sd, a, b, (56, 232, 255, 225), 88)
    sg = sg.filter(ImageFilter.GaussianBlur(36))
    img = Image.alpha_composite(img, sg)

    # Crisp border + multi-pass neon 'A'
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([pad, pad, s - pad, s - pad], radius=rad, outline=(56, 232, 255, 130), width=14)
    for a, b in segs:
        round_line(d, a, b, (56, 232, 255, 255), 54)
    for a, b in segs:
        round_line(d, a, b, (240, 252, 255, 255), 22)

    # Glowing fingertip energy orb on right stroke end
    nx, ny = right_foot
    ng = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    nd = ImageDraw.Draw(ng)
    nd.ellipse([nx - 88, ny - 88, nx + 88, ny + 88], fill=(56, 232, 255, 210))
    ng = ng.filter(ImageFilter.GaussianBlur(28))
    img = Image.alpha_composite(img, ng)

    d2 = ImageDraw.Draw(img)
    d2.ellipse([nx - 36, ny - 36, nx + 36, ny + 36], fill=(255, 255, 255, 255))
    d2.ellipse([728, 258, 768, 298], fill=(52, 211, 153, 255))
    d2.ellipse([248, 356, 276, 384], fill=(251, 191, 36, 240))

    return img.resize((size, size), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    base = make_icon(512)
    base.save(OUT, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    base.save(OUT.with_suffix(".png"))
    print("Icon saved:", OUT)
