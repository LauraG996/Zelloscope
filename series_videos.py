#!/usr/bin/env python3
"""Two videos from a track_series.py result folder: the foam's movement, and its cell anisotropy.

Reads <results>/cells.csv and steps.csv (written by track_series.py) and draws, for every image of the
series, a map of the foam in the jig's frame (camera movement already taken out), with smooth
cross-fades between images. Each video is also saved as a smooth GIF.

  movement.mp4     every point coloured by how far the foam there has moved since image 1 (mm), with
                   arrows for the direction; beside it, how far each slice has moved vs its depth
  (both play forward and back again, so they loop; --no-loop plays them once)
  anisotropy.mp4   every point coloured by the local cell width / height (red = flattened, white =
                   round, blue = taller than wide); beside it, width / height of each quarter of the
                   foam vs compression, with the current image marked

The maps average the cells within ~2.5 mm, so single badly outlined cells don't show.

Example:
  python series_videos.py segmentation_test/series_results
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402

W, H, DPI = 1920, 1080, 120
QCOL = ["#9bb5d8", "#5b8fd1", "#1c5cab", "#c4302f"]
GRID_MM, SMOOTH_MM = 0.5, 2.5


def load(folder: Path):
    cells = pd.read_csv(folder / "cells.csv")
    steps = pd.read_csv(folder / "steps.csv")
    cells = cells[(cells.width_mm > 0) & (cells.height_mm > 0)].copy()
    first = cells[cells.image == 1].set_index("cell")
    cells["x0"] = cells.cell.map(first.x_mm)
    cells["y0"] = cells.cell.map(first.y_mm)
    cells = cells.dropna(subset=["x0", "y0"])
    cells["dx"], cells["dy"] = cells.x_mm - cells.x0, cells.y_mm - cells.y0
    lo, hi = cells.y0.quantile(0.005), cells.y0.quantile(0.995)
    cells["q"] = np.clip(((cells.y0 - lo) / (hi - lo) * 4).astype(int), 0, 3)
    cells["depth"] = np.clip((cells.y0 - lo) / (hi - lo), 0, 1)
    return cells, steps


def grid_map(sub: pd.DataFrame, values: dict, box):
    """Local means on a grid in mm: {name: (numerator column, denominator column or None)}."""
    x0, x1, y0, y1 = box
    nx, ny = int((x1 - x0) / GRID_MM) + 1, int((y1 - y0) / GRID_MM) + 1
    ix = ((sub.x_mm - x0) / GRID_MM).astype(int).clip(0, nx - 1).to_numpy()
    iy = ((sub.y_mm - y0) / GRID_MM).astype(int).clip(0, ny - 1).to_numpy()
    k = max(3, int(SMOOTH_MM / GRID_MM) | 1)
    cnt = np.zeros((ny, nx))
    np.add.at(cnt, (iy, ix), 1)
    cnt_s = uniform_filter(cnt, k)
    occupied = uniform_filter(cnt, 3) > 0.05  # only where there is foam
    out = {}
    for name, (num, den) in values.items():
        a = np.zeros((ny, nx))
        np.add.at(a, (iy, ix), sub[num].to_numpy())
        a = uniform_filter(a, k)
        if den is None:
            r = a / np.maximum(cnt_s, 1e-9)
        else:
            b = np.zeros((ny, nx))
            np.add.at(b, (iy, ix), sub[den].to_numpy())
            r = a / np.maximum(uniform_filter(b, k), 1e-9)
        out[name] = np.where(occupied, r, np.nan)
    return out


def render(fig) -> np.ndarray:
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def movement_frames(cells, steps, title):
    K = int(cells.image.max())
    box = (cells.x_mm.min() - 2, cells.x_mm.max() + 2, cells.y_mm.min() - 2, cells.y_mm.max() + 2)
    vmax = np.nanpercentile(np.hypot(cells.dx, cells.dy), 99.5)
    bins = np.linspace(0, 1, 21)
    frames = []
    for k in range(1, K + 1):
        sub = cells[cells.image == k].copy()
        sub["mag"] = np.hypot(sub.dx, sub.dy)
        m = grid_map(sub, {"mag": ("mag", None), "dx": ("dx", None), "dy": ("dy", None)}, box)
        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
        ax = fig.add_axes([0.04, 0.08, 0.52, 0.80])
        im = ax.imshow(m["mag"], cmap="viridis", vmin=0, vmax=vmax, extent=[box[0], box[1], box[3], box[2]],
                       interpolation="bilinear")
        ax.set_facecolor("#1a1a1a")
        # direction arrows on a coarse grid
        step = max(1, int(4 / GRID_MM))
        gy, gx = np.mgrid[0:m["mag"].shape[0]:step, 0:m["mag"].shape[1]:step]
        X, Y = box[0] + gx * GRID_MM, box[2] + gy * GRID_MM
        U, V = m["dx"][::step, ::step], m["dy"][::step, ::step]
        ok = ~np.isnan(U) & (np.hypot(U, V) > 0.15 * vmax)
        arrow_scale = vmax / (0.85 * step * GRID_MM)  # the longest arrow just fits one grid spacing
        ax.quiver(X[ok], Y[ok], U[ok], V[ok], color="white", angles="xy", scale_units="xy", scale=arrow_scale,
                  width=0.003, headwidth=4, alpha=0.9)
        ax.set_aspect("equal")
        ax.set_xlabel("mm")
        ax.set_ylabel("mm (jig frame)")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("distance moved since image 1 [mm]")
        ax.set_title("How far the foam has moved (arrows: direction, longer = further)", loc="left", fontsize=12)
        # vertical movement vs starting depth
        a2 = fig.add_axes([0.67, 0.12, 0.30, 0.72])
        for j in range(1, k + 1):
            s = cells[cells.image == j]
            prof = [s.dy[(s.depth >= p) & (s.depth < q)].median() for p, q in zip(bins[:-1], bins[1:])]
            a2.plot(prof, (bins[:-1] + bins[1:]) / 2, "-", color=plt.cm.viridis(j / K),
                    lw=3 if j == k else 1.2, alpha=1 if j == k else 0.5)
        lim = np.nanpercentile(np.abs(cells.dy), 99.5) * 1.1
        a2.set_xlim(-lim, lim)
        a2.axvline(0, color="k", lw=0.8)
        a2.set_ylim(1, 0)
        a2.set_xlabel("vertical movement [mm]  (− = up, + = down)")
        a2.set_ylabel("position in the foam at the start (0 = top)")
        a2.set_title("Each slice's vertical movement\n(thick = this image)", loc="left", fontsize=11)
        a2.grid(alpha=0.3)
        h = steps.foam_height_pct.iloc[k - 1]
        fig.text(0.04, 0.94, f"{title}   image {k} of {K}   foam height {h:+.1f}%", fontsize=16, weight="bold")
        frames.append(render(fig))
    return frames


def anisotropy_frames(cells, steps, title):
    K = int(cells.image.max())
    box = (cells.x_mm.min() - 2, cells.x_mm.max() + 2, cells.y_mm.min() - 2, cells.y_mm.max() + 2)
    comp = -steps.foam_height_pct.to_numpy()
    quart = np.array([[cells[(cells.image == k) & (cells.q == q)].width_mm.mean() /
                       cells[(cells.image == k) & (cells.q == q)].height_mm.mean() for q in range(4)]
                      for k in range(1, K + 1)])
    whole = np.array([cells[cells.image == k].width_mm.mean() / cells[cells.image == k].height_mm.mean()
                      for k in range(1, K + 1)])
    hi = max(1.6, np.nanpercentile(quart, 99) + 0.15)
    norm = TwoSlopeNorm(vmin=0.7, vcenter=1.0, vmax=hi)
    names = ["top quarter", "2nd quarter", "3rd quarter", "bottom quarter"]
    frames = []
    for k in range(1, K + 1):
        sub = cells[cells.image == k]
        m = grid_map(sub, {"wh": ("width_mm", "height_mm")}, box)
        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
        ax = fig.add_axes([0.04, 0.08, 0.52, 0.80])
        im = ax.imshow(m["wh"], cmap="RdBu_r", norm=norm, extent=[box[0], box[1], box[3], box[2]],
                       interpolation="bilinear")
        ax.set_facecolor("#1a1a1a")
        ax.set_aspect("equal")
        ax.set_xlabel("mm")
        ax.set_ylabel("mm (jig frame)")
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("cell width / height\n(red = flattened, white = round, blue = tall)")
        ax.set_title("Cell shape across the foam", loc="left", fontsize=12)
        a2 = fig.add_axes([0.67, 0.12, 0.30, 0.72])
        for q in range(4):
            a2.plot(comp, quart[:, q], "-", color=QCOL[q], lw=1.5, alpha=0.35)
            a2.plot(comp[:k], quart[:k, q], "o-", color=QCOL[q], lw=2.2, ms=4, label=names[q])
        a2.plot(comp[:k], whole[:k], "k--", lw=1.5, label="whole foam")
        a2.axvline(comp[k - 1], color="#888888", lw=1, ls=":")
        a2.set_xlabel("compression of the foam [%]")
        a2.set_ylabel("cell width / height")
        a2.set_ylim(min(0.9, np.nanmin(quart) - 0.03), np.nanmax(quart) + 0.05)
        a2.set_title("Width / height by quarter of the foam", loc="left", fontsize=11)
        a2.legend(fontsize=9, frameon=False, loc="upper left")
        a2.grid(alpha=0.3)
        fig.text(0.04, 0.94, f"{title}   image {k} of {K}   foam height {steps.foam_height_pct.iloc[k - 1]:+.1f}%"
                             f"   width/height {whole[k - 1]:.2f}", fontsize=16, weight="bold")
        frames.append(render(fig))
    return frames


def write(frames, dst: Path, hold=1.6, fade=0.6, fps=25, loop=True) -> None:
    """MP4 (+ GIF). With loop, the series plays forward and then back to the start, so the video
    loops seamlessly (compression, then release back to image 1)."""
    if loop and len(frames) > 2:
        frames = frames + frames[-2:0:-1]  # ... K-1, K, K-1, ..., 2 (then the video restarts at 1)
    import imageio_ffmpeg
    gen = imageio_ffmpeg.write_frames(str(dst), (W, H), fps=fps, codec="libx264", pix_fmt_out="yuv420p",
                                      quality=7, macro_block_size=8)
    gen.send(None)
    seq = []
    for i, f in enumerate(frames):
        seq += [f] * int(hold * fps)
        if i + 1 < len(frames):
            n = int(fade * fps)
            seq += [cv2.addWeighted(f, 1 - j / (n + 1), frames[i + 1], j / (n + 1), 0) for j in range(1, n + 1)]
    if loop:  # fade from the last frame (image 2) back into the first, which the video restarts with
        n = int(fade * fps)
        seq += [cv2.addWeighted(frames[-1], 1 - j / (n + 1), frames[0], j / (n + 1), 0) for j in range(1, n + 1)]
    else:
        seq += [frames[-1]] * int(hold * fps)
    for f in seq:
        gen.send(np.ascontiguousarray(f))
    gen.close()
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(frames):
            cv2.imwrite(f"{tmp}/f{i:03d}.png", cv2.cvtColor(cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA),
                                                            cv2.COLOR_RGB2BGR))
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "0.8", "-i", f"{tmp}/f%03d.png",
                        "-vf", "palettegen=max_colors=256:stats_mode=full", f"{tmp}/p.png"], check=True)
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "0.8", "-i", f"{tmp}/f%03d.png", "-i",
                        f"{tmp}/p.png", "-lavfi", "paletteuse=dither=sierra2_4a", "-loop", "0",
                        str(dst.with_suffix(".gif"))], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="a track_series.py output folder (with cells.csv and steps.csv)")
    ap.add_argument("-o", "--out", type=Path, default=None, help="output folder (default: the results folder)")
    ap.add_argument("--title", default="", help="title shown in the videos")
    ap.add_argument("--no-loop", action="store_true", help="play once forward instead of forward and back")
    args = ap.parse_args()
    out = args.out or args.results
    out.mkdir(parents=True, exist_ok=True)
    cells, steps = load(args.results)
    print("movement video...")
    write(movement_frames(cells, steps, args.title), out / "movement.mp4", loop=not args.no_loop)
    print("anisotropy video...")
    write(anisotropy_frames(cells, steps, args.title), out / "anisotropy.mp4", loop=not args.no_loop)
    print(f"wrote {out / 'movement.mp4'} and {out / 'anisotropy.mp4'} (+ .gif)")


if __name__ == "__main__":
    main()
