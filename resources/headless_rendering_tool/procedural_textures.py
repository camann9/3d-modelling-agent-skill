#!/usr/bin/env python3
"""
Seamless Procedural Wood-Grain Texture Generator for the 3D Modelling Skill.

Pure NumPy + Pillow (zero external assets). Generates seamless 1024x1024 JPEG wood
textures with grain flowing strictly along texture V (vertical image axis) so
grain-aligned UV mapping (`lumber_aligned_uv` / `make_wood_box`) aligns cleanly
along any board's longitudinal axis.

Includes cabinet-grade hardwood and exterior softwood presets:
  - american_walnut       : Rich chocolate-brown cathedral walnut
  - quartersawn_white_oak : Golden honey oak with straight grain & ray fleck
  - natural_cherry        : Warm cinnamon-amber satin cherry
  - smoked_oak            : Deep roasted dark-brown fumed oak
  - clear_redwood         : Warm cinnamon-red exterior clear heart redwood
  - western_red_cedar     : Warm amber-tan exterior cedar
  - white_stained_pine    : Semi-transparent white-washed pine
  - light_brown_pine      : Warm honey-brown stained pine
  - sage_stained_pine     : Muted gray-green stained pine
"""

import io
import math
import os
import numpy as np
from PIL import Image


def _periodic_fbm(u: np.ndarray, v: np.ndarray, freqs, amps, phases_u, phases_v) -> np.ndarray:
    """Fast deterministic periodic 2D sum-of-sines noise (100% seamless on [0, 1)^2)."""
    out = np.zeros_like(u, dtype=np.float32)
    tau = np.float32(2.0 * math.pi)
    for (fu, fv), amp, pu, pv in zip(freqs, amps, phases_u, phases_v):
        out += np.float32(amp) * np.sin(tau * (fu * u + fv * v) + pu) * np.cos(tau * (fv * u - fu * v) + pv)
    return out


def generate_wood_texture_array(
    seed: int = 1105,
    base_rgb: tuple = (100, 68, 46),
    dark_rgb: tuple = (54, 34, 21),
    light_rgb: tuple = (132, 96, 68),
    ring_freq_u: float = 8.0,
    cathedral_amp: float = 0.85,
    grain_contrast: float = 0.48,
    pore_strength: float = 0.08,
    ray_fleck_strength: float = 0.0,
    plank_count: int = 5,
    plank_var: float = 0.085,
    size: int = 1024,
) -> np.ndarray:
    """Synthesize a seamless (size, size, 3) uint8 wood-grain image with grain along V."""
    rng = np.random.default_rng(seed)
    lin = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(lin, lin)  # u = across grain (X), v = along grain (Y)

    # Smooth elongated low-frequency grain wander stretched along V
    freqs = [(1, 1), (2, 1), (3, 1), (4, 1), (2, 2), (5, 1)]
    amps = [0.46, 0.28, 0.16, 0.09, 0.07, 0.05]
    pu = rng.uniform(0, 2 * math.pi, len(freqs)).astype(np.float32)
    pv = rng.uniform(0, 2 * math.pi, len(freqs)).astype(np.float32)
    warp = _periodic_fbm(u, v, freqs, amps, pu, pv)

    # Broad subtle cathedral heartwood arch
    arch = np.sin(2.0 * math.pi * (1.0 * u + 0.06 * np.sin(2.0 * math.pi * v))) * np.cos(
        2.0 * math.pi * (1.0 * v + 0.15)
    )

    # Glued solid-lumber staves with independent phase shifts per board
    if plank_count > 1:
        stave_idx = np.floor(u * plank_count).astype(np.int32) % plank_count
        stave_offsets = rng.uniform(-plank_var, plank_var, plank_count).astype(np.float32)
        stave_phase = rng.uniform(0.0, 1.0, plank_count).astype(np.float32)
        stave_tone = stave_offsets[stave_idx]
        stave_ph = stave_phase[stave_idx]
        stave_frac = (u * plank_count) % 1.0
        seam = np.exp(-((np.minimum(stave_frac, 1.0 - stave_frac)) / 0.006) ** 2) * 0.045
    else:
        stave_tone = np.float32(0.0)
        stave_ph = np.float32(0.0)
        seam = np.float32(0.0)

    # Smooth natural growth rings
    ring_coord = ring_freq_u * u + cathedral_amp * (warp + 0.45 * arch) + stave_ph
    s1 = np.sin(2.0 * math.pi * ring_coord)
    s2 = np.sin(4.0 * math.pi * ring_coord + 0.35)
    rings = np.clip(0.5 + 0.38 * s1 + 0.12 * s2, 0.0, 1.0)
    rings = 0.5 + (rings - 0.5) * 0.85

    # Fine elongated vessel pores / fibers strictly along V
    fine_freqs = [(29, 1), (47, 1), (71, 2), (103, 2)]
    fine_amps = [0.42, 0.30, 0.18, 0.12]
    fpu = rng.uniform(0, 2 * math.pi, len(fine_freqs)).astype(np.float32)
    fpv = rng.uniform(0, 2 * math.pi, len(fine_freqs)).astype(np.float32)
    fibers = _periodic_fbm(u, v, fine_freqs, fine_amps, fpu, fpv)

    # Broad subtle heartwood/sapwood color drift
    cloud_freqs = [(1, 1), (2, 1), (1, 2)]
    cloud_amps = [0.5, 0.3, 0.2]
    cpu = rng.uniform(0, 2 * math.pi, len(cloud_freqs)).astype(np.float32)
    cpv = rng.uniform(0, 2 * math.pi, len(cloud_freqs)).astype(np.float32)
    cloud = _periodic_fbm(u, v, cloud_freqs, cloud_amps, cpu, cpv) * 0.075

    # Optional quarter-sawn medullary ray flecks
    fleck = np.zeros_like(u, dtype=np.float32)
    if ray_fleck_strength > 0.0:
        rf_freqs = [(3, 13), (5, 21), (8, 31)]
        rf_amps = [0.45, 0.35, 0.20]
        rpu = rng.uniform(0, 2 * math.pi, len(rf_freqs)).astype(np.float32)
        rpv = rng.uniform(0, 2 * math.pi, len(rf_freqs)).astype(np.float32)
        raw_rf = _periodic_fbm(u, v, rf_freqs, rf_amps, rpu, rpv)
        fleck = np.clip((raw_rf - 0.24) * 2.0, 0.0, 1.0) * ray_fleck_strength

    t = np.clip(
        0.5 + (rings - 0.5) * grain_contrast + fibers * pore_strength + stave_tone + cloud - seam + fleck,
        0.0,
        1.0,
    )

    dark = np.array(dark_rgb, dtype=np.float32).reshape(1, 1, 3)
    base = np.array(base_rgb, dtype=np.float32).reshape(1, 1, 3)
    light = np.array(light_rgb, dtype=np.float32).reshape(1, 1, 3)

    t3 = t[:, :, None]
    lo_mask = (t3 < 0.5).astype(np.float32)
    col_lo = dark + (base - dark) * (t3 * 2.0)
    col_hi = base + (light - base) * ((t3 - 0.5) * 2.0)
    rgb = lo_mask * col_lo + (1.0 - lo_mask) * col_hi

    noise = rng.normal(0.0, 1.4, (size, size, 1)).astype(np.float32)
    return np.clip(rgb + noise, 0.0, 255.0).astype(np.uint8)


WOOD_SPECIES = {
    "american_walnut": {
        "filename": "wood_american_walnut.jpg",
        "label": "American Black Walnut",
        "params": dict(
            seed=1105,
            base_rgb=(100, 68, 46),
            dark_rgb=(54, 34, 21),
            light_rgb=(132, 96, 68),
            ring_freq_u=7.5,
            cathedral_amp=0.95,
            grain_contrast=0.52,
            pore_strength=0.085,
            ray_fleck_strength=0.0,
            plank_count=5,
            plank_var=0.09,
        ),
    },
    "quartersawn_white_oak": {
        "filename": "wood_quartersawn_white_oak.jpg",
        "label": "Quarter-Sawn White Oak",
        "params": dict(
            seed=2205,
            base_rgb=(194, 158, 112),
            dark_rgb=(150, 114, 74),
            light_rgb=(224, 196, 154),
            ring_freq_u=13.0,
            cathedral_amp=0.28,
            grain_contrast=0.40,
            pore_strength=0.095,
            ray_fleck_strength=0.22,
            plank_count=6,
            plank_var=0.08,
        ),
    },
    "natural_cherry": {
        "filename": "wood_natural_cherry.jpg",
        "label": "Warm Natural Cherry",
        "params": dict(
            seed=3305,
            base_rgb=(146, 80, 52),
            dark_rgb=(98, 46, 26),
            light_rgb=(180, 114, 78),
            ring_freq_u=8.0,
            cathedral_amp=0.72,
            grain_contrast=0.42,
            pore_strength=0.065,
            ray_fleck_strength=0.03,
            plank_count=5,
            plank_var=0.095,
        ),
    },
    "smoked_oak": {
        "filename": "wood_smoked_oak.jpg",
        "label": "Smoked Espresso Fumed Oak",
        "params": dict(
            seed=4405,
            base_rgb=(64, 45, 34),
            dark_rgb=(32, 21, 16),
            light_rgb=(96, 70, 54),
            ring_freq_u=9.5,
            cathedral_amp=0.80,
            grain_contrast=0.55,
            pore_strength=0.10,
            ray_fleck_strength=0.06,
            plank_count=5,
            plank_var=0.08,
        ),
    },
    "clear_redwood": {
        "filename": "wood_clear_redwood.jpg",
        "label": "Clear Heart Redwood",
        "params": dict(
            seed=5105,
            base_rgb=(146, 80, 45),
            dark_rgb=(94, 46, 24),
            light_rgb=(182, 110, 68),
            ring_freq_u=9.0,
            cathedral_amp=0.68,
            grain_contrast=0.46,
            pore_strength=0.08,
            ray_fleck_strength=0.0,
            plank_count=1,
            plank_var=0.0,
        ),
    },
    "western_red_cedar": {
        "filename": "wood_western_red_cedar.jpg",
        "label": "Western Red Cedar",
        "params": dict(
            seed=5205,
            base_rgb=(172, 114, 68),
            dark_rgb=(122, 74, 40),
            light_rgb=(206, 152, 102),
            ring_freq_u=10.0,
            cathedral_amp=0.62,
            grain_contrast=0.44,
            pore_strength=0.075,
            ray_fleck_strength=0.0,
            plank_count=1,
            plank_var=0.0,
        ),
    },
    "white_stained_pine": {
        "filename": "wood_white_stained_pine.jpg",
        "label": "White-Stained Pine",
        "params": dict(
            seed=5505,
            base_rgb=(241, 238, 231),
            dark_rgb=(218, 213, 203),
            light_rgb=(250, 248, 244),
            ring_freq_u=7.0,
            cathedral_amp=0.65,
            grain_contrast=0.34,
            pore_strength=0.045,
            ray_fleck_strength=0.0,
            plank_count=5,
            plank_var=0.045,
        ),
    },
    "light_brown_pine": {
        "filename": "wood_light_brown_pine.jpg",
        "label": "Light Brown Stained Pine",
        "params": dict(
            seed=6605,
            base_rgb=(176, 134, 90),
            dark_rgb=(134, 96, 58),
            light_rgb=(210, 172, 128),
            ring_freq_u=7.5,
            cathedral_amp=0.82,
            grain_contrast=0.46,
            pore_strength=0.075,
            ray_fleck_strength=0.0,
            plank_count=5,
            plank_var=0.085,
        ),
    },
    "sage_stained_pine": {
        "filename": "wood_sage_stained_pine.jpg",
        "label": "Sage Gray-Green Stained Pine",
        "params": dict(
            seed=7705,
            base_rgb=(120, 134, 124),
            dark_rgb=(96, 110, 100),
            light_rgb=(142, 155, 145),
            ring_freq_u=7.0,
            cathedral_amp=0.62,
            grain_contrast=0.34,
            pore_strength=0.05,
            ray_fleck_strength=0.0,
            plank_count=5,
            plank_var=0.05,
        ),
    },
}


def generate_wood_texture_pil(species: str = "american_walnut", size: int = 1024, quality: int = 92, **overrides) -> Image.Image:
    """
    Generate an in-memory JPEG-backed PIL.Image (`img.format == 'JPEG'`) for a wood species
    preset so trimesh GLB export embeds compact JPEG bytes in milliseconds without disk I/O.
    """
    if species not in WOOD_SPECIES:
        raise ValueError(f"Unknown wood species '{species}'. Available: {sorted(WOOD_SPECIES.keys())}")
    params = dict(WOOD_SPECIES[species]["params"])
    params["size"] = size
    params.update(overrides)
    rgb = generate_wood_texture_array(**params)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, optimize=True)
    buf.seek(0)
    img = Image.open(buf)
    img.load()
    img.format = "JPEG"
    return img


def ensure_wood_textures(out_dir: str, species: list = None, size: int = 1024, force: bool = False) -> dict:
    """Generate any missing wood-species JPEG textures into `out_dir` and return {species_key: abs_path}."""
    os.makedirs(out_dir, exist_ok=True)
    keys = list(WOOD_SPECIES.keys()) if species is None else list(species)
    paths = {}
    for key in keys:
        if key not in WOOD_SPECIES:
            raise ValueError(f"Unknown wood species '{key}'. Available: {sorted(WOOD_SPECIES.keys())}")
        spec = WOOD_SPECIES[key]
        path = os.path.join(out_dir, spec["filename"])
        if force or not os.path.exists(path):
            params = dict(spec["params"])
            params["size"] = size
            rgb = generate_wood_texture_array(**params)
            Image.fromarray(rgb).save(path, "JPEG", quality=92, optimize=True)
        paths[key] = os.path.abspath(path)
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate seamless procedural wood-grain JPEG textures")
    parser.add_argument("out_dir", help="Output directory for JPEG textures")
    parser.add_argument("--species", default="", help="Comma-separated species keys (default: all)")
    parser.add_argument("--size", type=int, default=1024, help="Texture size in pixels (default: 1024)")
    parser.add_argument("--force", action="store_true", help="Regenerate existing files")
    args = parser.parse_args()

    sp_list = [s.strip() for s in args.species.split(",") if s.strip()] or None
    out = ensure_wood_textures(args.out_dir, species=sp_list, size=args.size, force=args.force)
    for k, p in out.items():
        sz = os.path.getsize(p) / 1024.0
        print(f"Generated {k:24s} -> {p} ({sz:.1f} KB)")
