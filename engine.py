"""Local, non-destructive underwater correction. All processing is in RGB."""
from dataclasses import dataclass
from pathlib import Path
import io
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
EXTENSIONS = ("gpr", "dng", "jpg", "jpeg", "png", "webp", "tif", "tiff")

@dataclass(frozen=True)
class Settings:
    recovery: int = 0
    dehaze: int = 0
    exposure: float = 0.0
    contrast: int = 0
    shadows: int = 0
    highlights: int = 0
    warmth: int = 0
    tint: int = 0
    saturation: int = 0
    blue: int = 0
    denoise: int = 0
    sharpness: int = 0
    local_grade: int = 0

PRESETS = {
    "Original": Settings(),
    "Natural Ocean": Settings(28, 20, .20, 8, 24, 12, 3, 2, 6, 8, 16, 10),
    "Cinematic Blue": Settings(38, 32, .30, 15, 30, 20, 0, 3, 10, 28, 22, 14),
    "Tropical Turquoise": Settings(46, 22, .35, 7, 32, 16, 8, 0, 15, -20, 18, 10),
    "Cinematic Blue — Strong": Settings(blue=50, local_grade=100),
    "Tropical Turquoise — Strong": Settings(blue=-50, local_grade=100),
    "Deep Ocean": Settings(25, 38, .10, 22, 22, 24, -4, 2, 5, 30, 22, 12),
}

def srgb_to_linear(x):
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).astype(np.float32)

def linear_to_srgb(x):
    x = np.maximum(x, 0)
    return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055).astype(np.float32)

def converter_path(configured=""):
    configured = configured.strip() or os.environ.get("GPR_TOOLS", "").strip()
    if configured:
        path = Path(configured).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
        return shutil.which(configured)
    return shutil.which("gpr_tools")

def convert_gpr(src: Path, dst: Path, converter=""):
    exe = converter_path(converter)
    if not exe:
        raise RuntimeError("gpr_tools not found. See README: install GoPro SDK or convert GPR to DNG with Adobe DNG Converter, then import DNG.")
    try:
        p = subprocess.run([exe, "-i", str(src), "-o", str(dst)],
                           capture_output=True, text=True, timeout=180, check=False)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError("GPR conversion timed out after 180 seconds") from e
    if p.returncode or not dst.is_file() or not dst.stat().st_size:
        raise RuntimeError("GPR conversion failed: " + (p.stderr or p.stdout or str(p.returncode))[-500:])

def decode(data: bytes, filename: str, converter=""):
    """Return full-resolution display-referred sRGB float32 in [0,1].
    RAW is demosaiced to 16-bit linear sRGB first; then sRGB transfer applied.
    """
    ext = Path(filename).suffix.lower()
    if ext in (".gpr", ".dng"):
        import rawpy
        with tempfile.TemporaryDirectory(prefix="underwater-") as tmp:
            src = Path(tmp) / ("source" + ext)
            src.write_bytes(data)
            if ext == ".gpr":
                dst = Path(tmp) / "source.dng"
                convert_gpr(src, dst, converter)
                src = dst
            with rawpy.imread(str(src)) as raw:
                linear = raw.postprocess(use_camera_wb=True, no_auto_bright=True,
                    output_bps=16, output_color=rawpy.ColorSpace.sRGB,
                    gamma=(1, 1), bright=1.0, half_size=False)
            return np.clip(linear_to_srgb(linear.astype(np.float32) / 65535), 0, 1)
    # Preserve 16-bit RGB PNG/TIFF precision when the image is unprofiled.
    # Otherwise use Pillow's EXIF orientation and ICC color conversion.
    with Image.open(io.BytesIO(data)) as im:
        profile = im.info.get("icc_profile")
        is_srgb = not profile
        if profile:
            try:
                desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(profile))).lower()
                is_srgb = "srgb" in desc and "linear" not in desc
            except (OSError, ValueError, ImageCms.PyCMSError):
                pass
        if ext in (".png", ".tif", ".tiff") and is_srgb and im.getexif().get(274, 1) == 1:
            raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is not None and raw.dtype == np.uint16:
                if raw.ndim == 2:
                    raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGB)
                elif raw.shape[2] == 3:
                    raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
                else:
                    # Use the normal Pillow alpha-compositing path for RGBA.
                    raw = None
                if raw is not None:
                    return raw.astype(np.float32) / 65535
        im = ImageOps.exif_transpose(im)
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", rgba.size, "black"), rgba).convert("RGB")
        profile = im.info.get("icc_profile")
        if profile:
            try:
                im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                          ImageCms.createProfile("sRGB"), outputMode="RGB")
            except (OSError, ValueError, ImageCms.PyCMSError):
                pass
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255

def resize_preview(rgb, long_edge=1500):
    h, w = rgb.shape[:2]
    scale = min(1., long_edge / max(h, w))
    if scale == 1:
        return rgb.copy()
    return cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)

def luma(x):
    return x[..., 0] * .2126 + x[..., 1] * .7152 + x[..., 2] * .0722

def statistics(rgb):
    small = resize_preview(rgb, 512)
    q = np.percentile(small.reshape(-1, 3), [10, 50, 95], axis=0)
    # Avoid extreme amplification when practically no red information exists.
    red_gain = float(np.clip((q[1, 1] + .025) / (q[1, 0] + .025), 1, 3.2))
    lum = luma(small)
    low, high = map(float, np.percentile(lum, [2, 98]))
    return {"red_gain": red_gain, "black": low, "white": high,
            "median": float(np.median(lum)), "green_bias": float(q[1, 1] - q[1, 2])}

def automatic_settings(stats):
    red = int(np.clip((stats["red_gain"] - 1) * 29, 0, 60))
    return Settings(recovery=red, dehaze=int(np.clip(stats["black"]*250+12, 10, 45)),
        exposure=round(float(np.clip(np.log2(.43 / max(stats["median"], .06)) * .65, -.55, .65)) / .05) * .05,
        contrast=10, shadows=30, highlights=17, warmth=2,
        tint=int(np.clip(stats["green_bias"] * 45, -4, 8)),
        saturation=8, blue=12, denoise=14, sharpness=10)

def selective_grade(rgb, strength, blue):
    """Edge-aware approximate foreground/water grading, not object segmentation."""
    r, g, b = rgb.transpose(2, 0, 1)
    y = luma(rgb)
    water = np.clip((b-r-.055)/.24, 0, 1)*np.clip((y-.12)/.15, 0, 1)
    water = cv2.GaussianBlur(water, (0, 0), max(.7, max(y.shape)/500))
    foreground = (1-water)*np.clip((.65-y)/.35, 0, 1)
    base = cv2.GaussianBlur(y, (0, 0), max(1., max(y.shape)/100))
    curve = np.interp(y, [0,.04,.12,.25,.45,.65,.90,1],
                         [0,.045,.22,.38,.55,.72,.92,.99]).astype(np.float32)
    target = np.clip(curve+(y-base)*(.9+.45*foreground), .002, .99)
    out = rgb + (target-y)[...,None]
    out[...,0] += foreground*np.maximum((g+b)/2-r,0)*.95+foreground*.035
    out[...,1] -= foreground*.025
    out[...,2] -= foreground*.035
    protected = water*np.clip((.86-y)/.38,0,1)
    # Continuous blend, -50 turquoise / +50 blue.
    mix = np.clip((blue+50)/100,0,1)
    out[...,0] += protected*(-.08+.02*mix)
    out[...,1] += protected*(.045-.135*mix)
    out[...,2] += protected*(.06+.04*mix)
    surface = np.clip((y-.52)/.38,0,1)
    out[...,0] += surface*np.maximum((g+b)/2-r,0)*.55
    out[...,2] -= surface*.025
    np.clip(out,0,1,out=out)
    smooth = cv2.bilateralFilter(out,5,.06,2)
    out = cv2.addWeighted(out,.6,smooth,.4,0)
    return cv2.addWeighted(rgb,1-strength/100,out,strength/100,0)

def apply(rgb, s: Settings, stats=None):
    """Processing in float32; never mutates the original. Preview and export share statistics."""
    if s == Settings():
        return rgb.copy()
    stats = stats or statistics(rgb)
    x = selective_grade(rgb, s.local_grade, s.blue) if s.local_grade else rgb.astype(np.float32, copy=True)
    # Adaptive red-channel lift, gated by existing brightness and chroma.
    # No hallucinated colors or object reconstruction.
    if s.recovery:
        g, b = x[..., 1], x[..., 2]
        r = x[..., 0]
        deficit = np.maximum((g + b) * .5 - r, 0)
        gain = np.clip(stats["red_gain"] - 1, .0, 1.5)
        protection = 1 - .85 * np.clip((np.maximum(g,b)-.55)/.4,0,1)
        r[:] = r + deficit * min(.90, s.recovery / 100 * (.65 + .35*gain)) * protection
    if s.warmth or s.tint:
        x[..., 0] *= 1 + s.warmth * .003 + s.tint * .0014
        x[..., 1] *= 1 - s.tint * .0028
        x[..., 2] *= 1 - s.warmth * .003 + s.tint * .0014
    if s.blue and not s.local_grade:
        water = np.clip((np.maximum(x[...,1], x[...,2]) - x[...,0]) * 2.2, 0, 1)
        x[..., 1] *= 1 - water * s.blue * .004
        x[..., 2] *= 1 + water * s.blue * .0025
    np.clip(x, 0, 1, out=x)
    if s.exposure:
        x = linear_to_srgb(srgb_to_linear(x) * 2 ** s.exposure)
    if s.shadows or s.highlights:
        y = luma(x)
        delta = (s.shadows / 100 * .48 * (1-y)**3 * np.sqrt(np.clip(y, 0, 1))
                 - s.highlights / 100 * .24 * np.clip(y,0,1)**4)
        x += delta[..., None]
    if s.dehaze:
        # Luminance-based black-point correction + coarse local contrast.
        # This is photographic haze reduction, not a physical depth estimator.
        y = luma(x)
        strength = s.dehaze / 100
        black = min(stats["black"] * .65, .18) * strength
        local = cv2.GaussianBlur(y, (0,0), max(1., max(y.shape)/90))
        target = (y - black) / max(1-black, .8) + (y-local) * strength * .55
        x *= (np.maximum(target, 0) / np.maximum(y, .025))[...,None]
    if s.contrast:
        y = luma(x)
        x += ((y-.5) * s.contrast / 100 * .7)[...,None]
    if s.saturation:
        y = luma(x)
        x = y[...,None] + (x-y[...,None]) * (1 + s.saturation / 100)
    np.clip(x, 0, 1, out=x)
    if s.denoise:
        # Edge-preserving smoothing, mixed at low strength.
        smooth = cv2.bilateralFilter(x, 5, .035 + s.denoise*.001, 2.0)
        x = cv2.addWeighted(x, 1-s.denoise/130, smooth, s.denoise/130, 0)
    if s.sharpness:
        y = luma(x)
        detail = y - cv2.GaussianBlur(y,(0,0), .85)
        x += (detail * s.sharpness / 100 * .9)[...,None]
    return np.clip(x, 0, 1).astype(np.float32, copy=False)

def u8(rgb):
    return np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8)

def split_view(before, after, percent):
    out = u8(after)
    edge = round(out.shape[1] * percent / 100)
    out[:, :edge] = u8(before[:, :edge])
    if 0 < edge < out.shape[1]:
        out[:, max(0,edge-1):min(out.shape[1],edge+1)] = 235
    return out

def encode(rgb, fmt="JPEG", quality=96):
    buf = io.BytesIO()
    if fmt == "TIFF (16-bit)":
        import tifffile
        tifffile.imwrite(buf, np.rint(np.clip(rgb,0,1)*65535).astype(np.uint16),
                          photometric="rgb", metadata=None, iccprofile=ICC)
        return buf.getvalue(), ".tiff", "image/tiff"
    img = Image.fromarray(u8(rgb))
    if fmt == "PNG":
        img.save(buf, format="PNG", icc_profile=ICC)
        return buf.getvalue(), ".png", "image/png"
    img.save(buf, format="JPEG", quality=quality, subsampling=0, icc_profile=ICC)
    return buf.getvalue(), ".jpg", "image/jpeg"

def safe_stem(name):
    import re
    stem = Path(name.replace("\\", "/")).stem
    return re.sub(r"[^a-zA-Z0-9._-]", "_", stem).strip(".")[:120] or "photo"

def export_photo(name, data, settings, fmt, quality=96, converter="", auto=False):
    arr = decode(data, name, converter)
    stats = statistics(arr)
    adjusted = apply(arr, automatic_settings(stats) if auto else settings, stats)
    return encode(adjusted, fmt, quality)

def export_batch(photos, settings, fmt, quality=96, converter="", auto=False, progress=None):
    """Render sequentially; retain successes even when individual files fail."""
    import json
    import zipfile
    from dataclasses import asdict
    buff = io.BytesIO()
    errors = []
    done = 0
    with zipfile.ZipFile(buff,"w",compression=zipfile.ZIP_STORED) as z:
        for i,(name,data) in enumerate(photos):
            try:
                payload, ext, _ = export_photo(name,data,settings,fmt,quality,converter,auto)
                z.writestr(f"{i+1:03d}_{safe_stem(name)}_edited{ext}", payload)
                done += 1
            except Exception as exc:
                errors.append(f"{name}: {exc}")
            if progress:
                progress(i+1, len(photos))
        if errors:
            z.writestr("export_errors.txt","\n".join(errors))
        z.writestr("settings.json", json.dumps({"mode":"per-photo auto" if auto else "shared sliders",
                     "settings":None if auto else asdict(settings)}, indent=2))
    return buff.getvalue(), done, errors
