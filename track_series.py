#!/usr/bin/env python3
"""Track every foam cell through a compression series and report how the foam deforms.

Input: the images of one series (file-name order = compression order) with their Zelloscope
segmentations. Every cell of the first image is followed through all images: the motion between
images is measured from the image texture (feature matching + optical flow, see track_cell.py),
each cell is carried along with it and matched to a segmented cell in the next image. Cells that
match cleanly in every image ("clean") give reliable shapes; for the others the outline carried
along by the measured motion is used, so positions (and therefore strains) are known for all.
Positions are measured relative to the jig: camera/jig movement between shots is taken out using
features outside the foam.

Outputs (default: <folder>/series_results/):
  summary.png / summary.pdf     one-page summary with the key numbers and figures
  summary.txt                   the key numbers as text
  steps.csv                     per image: applied compression (plate gap), measured foam height and
                                width change, strain per quarter, band contrast, tracking quality
  cells.csv                     per cell and image: position (mm, jig frame), area, height, width,
                                aspect ratio, angle, match status
  structure.csv                 cell structure of the first image (size, shape, orientation, neighbours)
  fig_compression.png           strain of each quarter of the foam vs applied compression
  fig_strain_profile.png        strain through the height of the foam, every image (heat map + lines)
  fig_strain_maps.png           2D maps of vertical, sideways and shear strain at three stages
  fig_cells.png                 how cells change: by starting size, orientation and depth
  video.mp4 / video.gif         every cell coloured by where it started, and by how far it moved

Examples:
  python track_series.py segmentation_test --match 2026-12-01_11-
  python track_series.py --files img1.png seg1.png img2.png seg2.png img3.png seg3.png
  python track_series.py segmentation_test --match 2026-12-01_11- --no-video
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.interpolate import griddata  # noqa: E402

import foam_anisotropy as fa  # noqa: E402
import track_cell as tc  # noqa: E402
from cell_analysis import neighbour_info  # noqa: E402
from segmentation_score import JIG_MM_PER_PX, _robust_line, plastic_mask  # noqa: E402

SEG_SUFFIXES = ("_seg", "_segmentation", "_segmented")
GOOD_IOU, LOST_IOU, SIZE_RATIO = 0.5, 0.25, 1.4
N_LAYERS = 20
INK, MUTED = "#222222", "#666666"
QUARTER_COLOURS = ["#9bb5d8", "#5b8fd1", "#1c5cab", "#c4302f"]


# ---------------------------------------------------------------- input
def natural_key(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.stem)]


def find_pairs(folder: Path, match: str) -> list[tuple[Path, Path]]:
    pairs = []
    for img in sorted(folder.glob("*.png"), key=natural_key):
        if match not in img.name or any(img.stem.endswith(s) for s in SEG_SUFFIXES):
            continue
        for s in SEG_SUFFIXES:
            seg = img.with_name(img.stem + s + ".png")
            if seg.exists():
                pairs.append((img, seg))
                break
    return pairs


# ---------------------------------------------------------------- tracking every cell
def carry(labels: np.ndarray, flow: np.ndarray, shape) -> np.ndarray:
    """Move every labelled pixel along the flow: the predicted label image in the next step."""
    ys, xs = np.nonzero(labels)
    fy = np.clip((ys * tc.FLOW_SCALE).astype(int), 0, flow.shape[0] - 1)
    fx = np.clip((xs * tc.FLOW_SCALE).astype(int), 0, flow.shape[1] - 1)
    nx = np.round(xs + flow[fy, fx, 0]).astype(int)
    ny = np.round(ys + flow[fy, fx, 1]).astype(int)
    ok = (nx >= 0) & (ny >= 0) & (nx < shape[1]) & (ny < shape[0])
    pred = np.zeros(shape, np.int32)
    pred[ny[ok], nx[ok]] = labels[ys[ok], xs[ok]]
    filled = cv2.dilate(pred.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
    return np.where(pred > 0, pred, filled)  # close 1-px holes from rounding


def best_matches(pred: np.ndarray, actual: np.ndarray, areas_actual: np.ndarray):
    m = (pred > 0) & (actual > 0)
    na = actual.max() + 1
    key = pred[m].astype(np.int64) * na + actual[m]
    u, cnt = np.unique(key, return_counts=True)
    a, b = u // na, u % na
    area_pred = np.bincount(pred.ravel(), minlength=pred.max() + 1)
    iou = cnt / (area_pred[a] + areas_actual[b] - cnt)
    order = np.lexsort((-iou, a))  # per predicted cell, best first
    first = np.r_[True, a[order][1:] != a[order][:-1]]
    sel = order[first]
    return dict(zip(a[sel], zip(b[sel], iou[sel]))), area_pred


def track_all(steps: list[dict], flows: list[np.ndarray]):
    """Follow every cell of the first image. Returns (tracked label images, status array [cells, steps-1], ids)."""
    L0 = steps[0]["labels"]
    ids = np.unique(L0)
    ids = ids[ids > 0]
    status = np.full((len(ids), len(steps) - 1), "", dtype=object)
    index = {int(i): n for n, i in enumerate(ids)}
    cur, tracked = L0, [L0]
    for k in range(len(steps) - 1):
        nxt = steps[k + 1]
        pred = carry(cur, flows[k], nxt["labels"].shape)
        best, area_pred = best_matches(pred, nxt["labels"], nxt["areas"])
        claim = {}
        for ai, (bi, v) in best.items():
            if v > claim.get(bi, (0, 0))[1]:
                claim[bi] = (ai, v)
        relabel = np.zeros(nxt["labels"].max() + 1, np.int32)
        unmatched = []
        for i in ids:
            n = index[int(i)]
            if i >= area_pred.size or area_pred[i] == 0:
                status[n, k] = "gone"
                continue
            bi, v = best.get(i, (0, 0.0))
            ratio = nxt["areas"][bi] / max(area_pred[i], 1) if bi else 0
            if v >= GOOD_IOU and 1 / SIZE_RATIO < ratio < SIZE_RATIO and claim.get(bi, (None,))[0] == i:
                status[n, k] = "good"
                relabel[bi] = i
            else:
                status[n, k] = "uncertain" if v >= LOST_IOU else "lost"
                unmatched.append(i)
        matched = relabel[nxt["labels"]]
        carried = np.where(np.isin(pred, np.array(unmatched, dtype=pred.dtype)), pred, 0)
        cur = np.where(matched > 0, matched, carried)
        tracked.append(cur)
    return tracked, status, ids


# ---------------------------------------------------------------- geometry in the jig frame
def camera_maps(steps: list[dict]) -> list[np.ndarray]:
    """3x3 maps from each image to the first image's frame (camera/jig movement taken out)."""
    cams = [np.eye(3)]
    for st in steps[:-1]:
        F = st.get("frame_to_next")
        cams.append(np.vstack([F, [0, 0, 1]]) @ cams[-1])
    return [np.linalg.inv(c) for c in cams]


def cell_geometry(L: np.ndarray, to0: np.ndarray, n: int) -> dict:
    """Per label: centroid, area and second moments, in the first image's frame."""
    ys, xs = np.nonzero(L)
    lab = L[ys, xs]
    cnt = np.bincount(lab, minlength=n).astype(float)
    c1 = np.maximum(cnt, 1)
    mx, my = np.bincount(lab, xs, n) / c1, np.bincount(lab, ys, n) / c1
    dx, dy = xs - mx[lab], ys - my[lab]
    cxx, cyy, cxy = (np.bincount(lab, v, n) / c1 for v in (dx * dx, dy * dy, dx * dy))
    P = np.c_[mx, my, np.ones(n)] @ to0.T
    A = to0[:2, :2]
    # covariance in the jig frame: A C A^T
    C = np.stack([np.stack([cxx, cxy], -1), np.stack([cxy, cyy], -1)], -2)
    C = A @ C @ A.T
    cxx, cyy, cxy = C[:, 0, 0], C[:, 1, 1], C[:, 0, 1]
    tr, det = cxx + cyy, cxx * cyy - cxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-9)
    angle = (np.degrees(0.5 * np.arctan2(-2 * cxy, cxx - cyy))) % 180  # long axis, ccw from horizontal
    area = cnt * abs(np.linalg.det(A))
    return {"x": P[:, 0], "y": P[:, 1], "area": area, "height": 4 * np.sqrt(np.maximum(cyy, 0)),
            "width": 4 * np.sqrt(np.maximum(cxx, 0)), "length": 4 * np.sqrt(l1), "short": 4 * np.sqrt(l2),
            "ar": np.sqrt(l1 / l2), "angle": angle, "present": cnt > 0}


def plate_gap(gray: np.ndarray, foam: np.ndarray) -> float | None:
    """Distance (px) between the top wall and the bottom plate at the middle of the foam."""
    plastic = plastic_mask(gray)
    ys, xs = np.nonzero(foam)
    if len(ys) == 0:
        return None
    cy = int(np.median(ys))
    x0, x1 = np.percentile(xs, 5), np.percentile(xs, 95)
    t, top, bot = [], [], []
    for x in range(int(x0), int(x1), 8):
        col = plastic[:, x]
        up, dn = np.flatnonzero(col[:cy][::-1]), np.flatnonzero(col[cy:])
        if len(up) and len(dn):
            t.append(x); top.append(cy - up[0]); bot.append(cy + dn[0])
    if len(t) < 10:
        return None
    rng = np.random.default_rng(0)
    t = np.array(t, float)
    lt = _robust_line(t, np.array(top, float), 12, rng)
    lb = _robust_line(t, np.array(bot, float), 12, rng)
    if lt is None or lb is None:
        return None
    xm = (x0 + x1) / 2
    return (lb[0] * xm + lb[1]) - (lt[0] * xm + lt[1])


# ---------------------------------------------------------------- analysis
def layer_strains(y0: np.ndarray, yk: np.ndarray, n_layers: int):
    """Local vertical strain in n_layers horizontal layers (by starting depth)."""
    lo, hi = np.percentile(y0, 0.5), np.percentile(y0, 99.5)
    edges = np.linspace(lo, hi, n_layers + 1)
    m0 = np.array([np.median(y0[(y0 >= a) & (y0 < b)]) for a, b in zip(edges[:-1], edges[1:])])
    mk = np.array([np.median(yk[(y0 >= a) & (y0 < b)]) for a, b in zip(edges[:-1], edges[1:])])
    return np.gradient(mk) / np.gradient(m0) - 1, (edges[:-1] + edges[1:]) / 2 - lo


def edge_extent(v0: np.ndarray, vk: np.ndarray, frac: float = 0.03) -> float:
    """Relative change of the distance between the outermost `frac` of cells on either side."""
    lo, hi = v0 < np.percentile(v0, 100 * frac), v0 > np.percentile(v0, 100 * (1 - frac))
    return (np.median(vk[hi]) - np.median(vk[lo])) / (np.median(v0[hi]) - np.median(v0[lo])) - 1


def strain_field(x0, y0, xk, yk, foam0: np.ndarray, spacing: float):
    """Deformation gradient on a grid in the first image's frame, from the cell displacements."""
    gx = np.arange(np.percentile(x0, 1), np.percentile(x0, 99), spacing)
    gy = np.arange(np.percentile(y0, 1), np.percentile(y0, 99), spacing)
    GX, GY = np.meshgrid(gx, gy)
    # drop cells whose movement disagrees with their neighbours (a wrong match or a carried outline
    # that drifted): each one would otherwise show up as a fake blob of strain around it
    from scipy.spatial import cKDTree
    ux0, uy0 = xk - x0, yk - y0
    tree = cKDTree(np.c_[x0, y0])
    _, nb = tree.query(np.c_[x0, y0], k=16)
    dev = np.hypot(ux0 - np.median(ux0[nb], axis=1), uy0 - np.median(uy0[nb], axis=1))
    ok = dev < max(0.4 * spacing, 3 * np.median(dev))
    pts = np.c_[x0[ok], y0[ok]]
    ux = griddata(pts, ux0[ok], (GX, GY), method="linear")
    uy = griddata(pts, uy0[ok], (GX, GY), method="linear")
    inside = foam0[np.clip(GY.astype(int), 0, foam0.shape[0] - 1), np.clip(GX.astype(int), 0, foam0.shape[1] - 1)]

    def smooth(u):
        v = np.where(np.isnan(u), 0, u)
        w = (~np.isnan(u)).astype(float)
        return ndimage.gaussian_filter(v, 1.0) / np.maximum(ndimage.gaussian_filter(w, 1.0), 1e-6)

    ux, uy = smooth(ux), smooth(uy)
    duy_dy, duy_dx = np.gradient(uy, spacing)
    dux_dy, dux_dx = np.gradient(ux, spacing)
    mask = inside & ~np.isnan(griddata(pts, ux0[ok], (GX, GY), method="linear"))
    nan = lambda a: np.where(mask, a, np.nan)  # noqa: E731
    return {"eyy": nan(duy_dy), "exx": nan(dux_dx), "shear": nan(dux_dy + duy_dx), "extent": (gx[0], gx[-1], gy[-1], gy[0])}


# ---------------------------------------------------------------- figures
def fig_compression(df: pd.DataFrame, dst: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), dpi=130, gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(1, len(df) + 1)
    a = ax[0]
    a.plot(x, df["foam_height_pct"], "k--", lw=1.5, label="whole foam (tracked cells)")
    names = ["top quarter", "2nd quarter", "3rd quarter", "bottom quarter (next to the plate)"]
    for q in range(4):
        a.plot(x, df[f"strain_q{q + 1}_pct"], "o-", color=QUARTER_COLOURS[q], lw=2.2, ms=5, label=names[q])
    a.set_xticks(x)
    a.set_xticklabels([f"{i}" for i in x])
    a.set_xlabel("image")
    a.set_ylabel("how much shorter than in image 1 [%]")
    a.set_title("How much each quarter of the foam is squeezed (lower = more squeezed)", loc="left", fontsize=11)
    a.legend(fontsize=9, frameon=False, loc="lower left")
    a.grid(alpha=0.3)
    b = ax[1]
    if df["applied_pct"].notna().any():
        b.plot(-df["applied_pct"], -df["foam_height_pct"], "o-", color="#1c5cab", lw=2, label="foam height (cells)")
        lim = max(-df["applied_pct"].min(), -df["foam_height_pct"].min()) * 1.08
        b.plot([0, lim], [0, lim], color=MUTED, lw=1, ls=":", label="equal")
        b.set_xlabel("applied compression: plate travel [%]")
        b.set_ylabel("measured compression of the foam [%]")
        b.set_title("Measured vs applied compression", loc="left", fontsize=11)
        b.legend(fontsize=9, frameon=False)
        b.grid(alpha=0.3)
    else:
        b.axis("off")
        b.text(0.5, 0.5, "plate not found: applied compression unknown", ha="center", color=MUTED)
    fig.tight_layout()
    fig.savefig(dst)
    plt.close(fig)


def fig_strain_profile(profile: np.ndarray, depth_mm: np.ndarray, totals, unit: str, dst: Path) -> None:
    K = profile.shape[0]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), dpi=130, gridspec_kw={"width_ratios": [1.5, 1]})
    vmin = min(-60, 100 * np.nanmin(profile))
    im = ax[0].imshow(100 * profile.T, aspect="auto", cmap="magma_r", vmin=vmin, vmax=0,
                      extent=[0.5, K + 0.5, depth_mm[-1] + (depth_mm[1] - depth_mm[0]) / 2, 0])
    ax[0].set_xticks(range(1, K + 1))
    ax[0].set_xticklabels([f"{k + 1}\n{100 * t:+.0f}%" for k, t in enumerate(totals)], fontsize=8)
    ax[0].set_xlabel("image (number below = whole foam)")
    ax[0].set_ylabel(f"depth in the foam at the start [{unit}] (0 = top)")
    ax[0].set_title("How much each layer is squeezed\n(black = not squeezed, lighter = more squeezed)", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=ax[0])
    cb.set_label("how much shorter than in image 1 [%]")
    for k in range(1, K):
        ax[1].plot(100 * profile[k], depth_mm, "-", color=plt.cm.viridis(k / max(K - 1, 1)),
                   label=f"image {k + 1} ({100 * totals[k]:+.0f}%)")
    ax[1].invert_yaxis()
    ax[1].set_xlabel("how much shorter than in image 1 [%]")
    ax[1].set_ylabel(f"depth at the start [{unit}]")
    ax[1].set_title("Same data as lines, one per image (further left = more squeezed)", loc="left", fontsize=10)
    ax[1].legend(fontsize=7, frameon=False)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(dst)
    plt.close(fig)


def fig_strain_maps(fields: list[tuple[int, dict]], totals, f_mm: float, unit: str, dst: Path) -> None:
    rows = [("eyy", "vertical strain [%]\n(negative = squeezed)", "magma_r"),
            ("exx", "sideways strain [%]\n(positive = spreading)", "RdBu_r"),
            ("shear", "shear strain [%]\n(sliding of layers)", "PuOr")]
    fig, ax = plt.subplots(len(rows), len(fields), figsize=(4.6 * len(fields), 12.5), dpi=120, squeeze=False)
    for j, (k, fld) in enumerate(fields):
        x0, x1, y1, y0 = (v * f_mm for v in fld["extent"])
        for i, (key, label, cmap) in enumerate(rows):
            a = ax[i, j]
            v = 100 * fld[key]
            if key == "eyy":
                lim = max(5, -np.nanpercentile(v, 2))
                im = a.imshow(v, cmap=cmap, vmin=-lim, vmax=0, extent=[x0, x1, y1, y0])
            else:
                lim = max(2, np.nanpercentile(np.abs(v), 98))
                im = a.imshow(v, cmap=cmap, vmin=-lim, vmax=lim, extent=[x0, x1, y1, y0])
            a.set_aspect("equal")
            if i == 0:
                a.set_title(f"image {k + 1}  (foam {100 * totals[k]:+.0f}%)", fontsize=11)
            if j == 0:
                a.set_ylabel(label, fontsize=9)
            a.tick_params(labelsize=7)
            cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"Strain maps on the foam as it was in image 1 (axes in {unit}, bottom plate at the bottom)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(dst)
    plt.close(fig)


def fig_cells(cells0: dict, cellsk: dict, clean: np.ndarray, depth_rel: np.ndarray, k: int, total: float,
              dst: Path) -> dict:
    """Area change of cleanly tracked cells vs starting size, orientation and depth."""
    s = clean & cells0["present"] & cellsk["present"]
    da = 100 * (cellsk["area"][s] / cells0["area"][s] - 1)
    dh = 100 * (cellsk["height"][s] / cells0["height"][s] - 1)
    out = {"n": int(s.sum())}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), dpi=130)
    # size
    a0 = cells0["area"][s]
    q = np.quantile(a0, [0, .25, .5, .75, 1])
    sizes = [np.median(da[(a0 >= lo) & (a0 <= hi)]) for lo, hi in zip(q[:-1], q[1:])]
    ax[0].bar(["smallest\nquarter", "2nd", "3rd", "largest\nquarter"], sizes, color="#1c5cab")
    ax[0].set_title("Area change by starting size", loc="left", fontsize=11)
    out["by_size"] = sizes
    # orientation: lean from vertical, only elongated cells
    ang = cells0["angle"][s]
    el = cells0["ar"][s] > 1.2
    tilt = np.abs(90 - ang)
    bins = [0, 15, 30, 45, 60, 75, 90]
    vals = [np.median(da[el & (tilt >= lo) & (tilt < hi)]) if (el & (tilt >= lo) & (tilt < hi)).sum() > 20 else np.nan
            for lo, hi in zip(bins[:-1], bins[1:])]
    ax[1].bar([f"{lo}-{hi}" for lo, hi in zip(bins[:-1], bins[1:])], vals, color="#5b8fd1")
    ax[1].set_xlabel("starting tilt of the long axis from vertical [deg]\n(0 = upright, 90 = lying flat)")
    ax[1].set_title("Area change by starting orientation (elongated cells)", loc="left", fontsize=11)
    out["by_tilt"] = vals
    # depth
    d = depth_rel[s]
    db = np.linspace(0, 1, 6)
    dvals = [np.median(da[(d >= lo) & (d <= hi)]) for lo, hi in zip(db[:-1], db[1:])]
    dhv = [np.median(dh[(d >= lo) & (d <= hi)]) for lo, hi in zip(db[:-1], db[1:])]
    xx = np.arange(5)
    ax[2].bar(xx - 0.2, dvals, 0.4, color="#1c5cab", label="area")
    ax[2].bar(xx + 0.2, dhv, 0.4, color="#c4302f", label="height")
    ax[2].set_xticks(xx)
    ax[2].set_xticklabels(["top", "", "middle", "", "bottom\n(plate)"])
    ax[2].set_title("Change by depth in the foam", loc="left", fontsize=11)
    ax[2].legend(fontsize=9, frameon=False)
    out["by_depth_area"], out["by_depth_height"] = dvals, dhv
    for a in ax:
        a.set_ylabel("median change since image 1 [%]")
        a.axhline(0, color="k", lw=0.8)
        a.grid(alpha=0.3, axis="y")
    fig.suptitle(f"Cleanly tracked cells ({out['n']}) at image {k + 1} (foam {100 * total:+.0f}%). Clean cells are the "
                 "ones that deformed least, so these values underestimate the deformation.",
                 fontsize=9.5, x=0.01, ha="left", color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(dst)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- video
def write_video(steps, tracked, ids, clean_all, geo, inv, f_mm: float, unit: str, heights, dst: Path) -> None:
    K = len(steps)
    nmax = max(t.max() for t in tracked) + 1
    x0, y0 = geo[0]["x"], geo[0]["y"]
    fy, fx = np.nonzero(steps[0]["footprint"])
    X0, X1, Y0, Y1 = fx.min(), fx.max(), fy.min(), fy.max()
    u = np.clip((x0 - X0) / (X1 - X0), 0, 1)
    v = np.clip((y0 - Y0) / (Y1 - Y0), 0, 1)
    hsv = np.zeros((nmax, 1, 3), np.uint8)
    hsv[:, 0, 0] = (u[:nmax] * 150).astype(np.uint8)
    hsv[:, 0, 1] = 230
    hsv[:, 0, 2] = (255 - v[:nmax] * 140).astype(np.uint8)
    ident = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[:, 0].astype(float)
    clean = np.zeros(nmax, bool)
    clean[ids[clean_all]] = True
    side = int(max(X1 - X0, Y1 - Y0) * 1.12)
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    PW = 900
    S = np.array([[PW / side, 0, PW / 2 - cx * PW / side], [0, PW / side, PW / 2 - cy * PW / side], [0, 0, 1]])
    cmap = plt.get_cmap("viridis")
    is_cell = np.zeros(nmax, bool)
    is_cell[ids] = True
    mv = [np.hypot(geo[k]["x"][:nmax] - x0[:nmax], geo[k]["y"][:nmax] - y0[:nmax]) for k in range(K)]
    mv_max = max(np.percentile(m[is_cell & geo[k]["present"][:nmax]], 99) for k, m in enumerate(mv)) or 1
    font = cv2.FONT_HERSHEY_SIMPLEX

    def panel(k, mode):
        M = (S @ inv[k])[:2]
        img = (cv2.warpAffine(steps[k]["rgb"], M, (PW, PW), flags=cv2.INTER_AREA) * 0.35).astype(np.uint8)
        Lk = np.where(steps[k]["footprint"], tracked[k], 0)
        L = cv2.warpAffine(Lk.astype(np.float32), M, (PW, PW), flags=cv2.INTER_NEAREST).astype(np.int64)
        col = ident.copy() if mode == "ident" else cmap(np.clip(mv[k] / mv_max, 0, 1))[:, :3] * 255
        col[0] = 0
        m = L > 0
        alpha = np.where(clean[L], 0.85, 0.55)[..., None]
        out = img.astype(float)
        out[m] = out[m] * (1 - alpha[m]) + col[L[m]] * alpha[m]
        # foam cells in this image that weren't followed from image 1 (e.g. foam pushed out sideways
        # past where it started): drawn light grey, so the whole foam shows and they read as "not tracked"
        seg_k = np.where(steps[k]["footprint"], steps[k]["labels"], 0)
        S_ = cv2.warpAffine(seg_k.astype(np.float32), M, (PW, PW), flags=cv2.INTER_NEAREST).astype(np.int64)
        covered = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        new = (S_ > 0) & ~covered
        out[new] = out[new] * 0.4 + np.array([170, 170, 170]) * 0.6
        walls_s = (S_ != np.roll(S_, 1, 0)) | (S_ != np.roll(S_, 1, 1))
        out[walls_s & new] *= 0.6
        walls = (L != np.roll(L, 1, 0)) | (L != np.roll(L, 1, 1))
        out[walls & m] *= 0.45
        return out.astype(np.uint8)

    bar = np.full((60, PW, 3), 255, np.uint8)
    bar[10:30, 60:PW - 60] = (cmap(np.linspace(0, 1, PW - 120))[:, :3] * 255).astype(np.uint8)[None]
    for t in np.linspace(0, 1, 5):
        cv2.putText(bar, f"{t * mv_max * f_mm:.1f}", (int(60 + t * (PW - 121)) - 12, 52), font, 0.45, (60, 60, 60), 1,
                    cv2.LINE_AA)
    cv2.putText(bar, unit, (PW - 50, 26), font, 0.5, (60, 60, 60), 1, cv2.LINE_AA)

    frames = []
    for k in range(K):
        fr = np.full((1080, 1920, 3), 255, np.uint8)
        fr[110:110 + PW, 40:40 + PW] = panel(k, "ident")
        fr[110:110 + PW, 980:980 + PW] = panel(k, "move")
        cv2.putText(fr, f"image {k + 1} of {K}    foam height {100 * heights[k]:+.1f}%    (aligned on the jig)",
                    (40, 45), font, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
        cv2.putText(fr, "every cell coloured by where it started (same colour = same cell)", (40, 95), font, 0.6,
                    (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(fr, "every cell coloured by how far it has moved since image 1", (980, 95), font, 0.6,
                    (60, 60, 60), 1, cv2.LINE_AA)
        fr[1015:1075, 980:980 + PW] = bar
        cv2.putText(fr, "strong colour = matched in every image; faded = position followed; grey = foam not followed from image 1",
                    (40, 1045), font, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        frames.append(fr)

    import imageio_ffmpeg
    gen = imageio_ffmpeg.write_frames(str(dst), (1920, 1080), fps=25, codec="libx264", pix_fmt_out="yuv420p",
                                      quality=6, macro_block_size=8)
    gen.send(None)
    hold, fade = 25, 12
    seq = []
    for i, fr in enumerate(frames):
        seq += [fr] * hold
        if i + 1 < K:
            seq += [cv2.addWeighted(fr, 1 - j / (fade + 1), frames[i + 1], j / (fade + 1), 0) for j in range(1, fade + 1)]
    for fr in seq + seq[::-1]:
        gen.send(np.ascontiguousarray(fr))
    gen.close()

    # smooth GIF: ffmpeg palette built for these frames, with dithering (no colour stripes)
    import subprocess
    import tempfile
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmp:
        order = list(range(K)) + list(range(K - 2, 0, -1))
        for i, k in enumerate(order):
            cv2.imwrite(f"{tmp}/f{i:03d}.png", cv2.cvtColor(cv2.resize(frames[k], (960, 540),
                                                                       interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR))
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "0.8", "-i", f"{tmp}/f%03d.png",
                        "-vf", "palettegen=max_colors=256:stats_mode=full", f"{tmp}/pal.png"], check=True)
        subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "0.8", "-i", f"{tmp}/f%03d.png",
                        "-i", f"{tmp}/pal.png", "-lavfi", "paletteuse=dither=sierra2_4a", "-loop", "0",
                        str(dst.with_suffix(".gif"))], check=True)


# ---------------------------------------------------------------- summary page
def summary_page(name: str, df: pd.DataFrame, struct: dict, cellstats: dict, onset, figs: dict, dst: Path,
                 unit: str) -> list[str]:
    last = df.iloc[-1]
    lines = [
        f"{len(df)} images, {struct['cells']} cells tracked",
        "",
        "Validation",
        (f"  applied compression (plate travel) {last['applied_pct']:+.1f}%, measured on the foam "
         f"{last['foam_height_pct']:+.1f}%\n  largest difference along the series "
         f"{np.nanmax(np.abs(df['foam_height_pct'] - df['applied_pct'])):.1f} percentage points")
        if pd.notna(last["applied_pct"]) else "  applied compression: plate not found",
        "",
        "Deformation",
        f"  final foam height {last['foam_height_pct']:+.1f}%, width {last['foam_width_pct']:+.1f}%",
        (f"  strain per quarter at the end (top -> bottom): " +
         ", ".join(f"{last[f'strain_q{q}_pct']:+.0f}%" for q in range(1, 5))),
        (f"  uneven compression (most vs least squeezed layer more than 10 points apart)\n"
         f"  starts at image {onset[0]} ({onset[1]:+.0f}% overall)") if onset else "  compression stays even throughout",
        "",
        "Structure (image 1)",
        (f"  median cell diameter {struct['diam_med']:.3g} {unit} (P10-P90 {struct['diam_p10']:.3g}-"
         f"{struct['diam_p90']:.3g}), median aspect ratio {struct['ar_med']:.2f}, mean neighbours "
         f"{struct['neighbours']:.2f}"),
        (f"  anisotropy DA {struct['DA']:.2f}, alignment {struct['alignment']:.2f}, "
         f"main direction {struct['direction']:.0f} deg"),
        "",
        f"Cells (cleanly tracked, n = {cellstats['n']}, at image {cellstats['k'] + 1})",
        ("  area change by starting size (small -> large): " +
         ", ".join(f"{v:+.0f}%" for v in cellstats["by_size"])),
        ("  height change by depth (top -> bottom): " +
         ", ".join(f"{v:+.0f}%" for v in cellstats["by_depth_height"])),
        "",
        "Tracking",
        (f"  clean matches per step: " + ", ".join(f"{v:.0f}%" for v in df["clean_step_pct"].iloc[1:])),
        f"  clean in every image: {struct['clean_all_pct']:.0f}%, never lost: {struct['never_lost_pct']:.0f}%",
    ]
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4
    fig.text(0.06, 0.965, "Foam compression series", fontsize=16, weight="bold", color=INK)
    fig.text(0.06, 0.945, name, fontsize=9, color=MUTED)
    fig.text(0.06, 0.925, "\n".join(lines), fontsize=7.6, color=INK, va="top", family="monospace")
    for key, (bottom, height) in [("compression", (0.43, 0.22)), ("profile", (0.215, 0.215)), ("cells", (0.01, 0.2))]:
        ax = fig.add_axes([0.04, bottom, 0.92, height])
        ax.imshow(plt.imread(figs[key]))
        ax.axis("off")
    with PdfPages(dst.with_suffix(".pdf")) as pdf:
        pdf.savefig(fig)
    fig.savefig(dst)
    plt.close(fig)
    return lines


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", help="folder with image.png + image_seg.png pairs")
    ap.add_argument("--match", default="", help="only images whose name contains this text")
    ap.add_argument("--files", type=Path, nargs="+", metavar="FILE", help="IMAGE SEG IMAGE SEG ... in order")
    ap.add_argument("-o", "--out", type=Path, default=None, help="output folder")
    ap.add_argument("--no-video", action="store_true", help="skip the video and GIF")
    ap.add_argument("--mm-per-px", type=float, default=JIG_MM_PER_PX,
                    help=f"image scale (default {JIG_MM_PER_PX}, from the jig's ruler)")
    ap.add_argument("--hue", type=int, nargs=2, default=fa.DEFAULT_HUE_RANGE, metavar=("MIN", "MAX"))
    ap.add_argument("--min-saturation", type=int, default=fa.DEFAULT_MIN_SATURATION)
    args = ap.parse_args()
    args.min_mm = args.max_mm = args.row = None
    args.no_colour_check = False

    if args.files:
        if len(args.files) % 2:
            raise SystemExit("--files takes pairs: IMAGE SEGMENTATION ...")
        pairs, base = list(zip(args.files[::2], args.files[1::2])), args.files[0].parent
    elif args.folder:
        pairs, base = find_pairs(args.folder, args.match), args.folder
    else:
        raise SystemExit("give a folder or --files")
    if len(pairs) < 2:
        raise SystemExit("need at least two image/segmentation pairs")
    out = args.out or base / "series_results"
    out.mkdir(parents=True, exist_ok=True)
    name = f"{pairs[0][0].stem} ... {pairs[-1][0].stem}"
    print(f"{len(pairs)} images:")
    steps = tc.load_steps(pairs, args, None)
    f_mm = steps[0]["mm_per_px"] or 1.0
    unit = "mm" if steps[0]["mm_per_px"] else "px"

    print("measuring the motion between images...")
    flows = [tc.flow_between(steps[k], steps[k + 1]) for k in range(len(steps) - 1)]
    print("tracking every cell...")
    tracked, status, ids = track_all(steps, flows)
    K = len(steps)
    nmax = max(t.max() for t in tracked) + 1
    inv = camera_maps(steps)
    geo = [cell_geometry(L, inv[k], nmax) for k, L in enumerate(tracked)]
    clean_upto = np.cumprod(status == "good", axis=1).astype(bool)  # clean through step k
    clean_all = clean_upto[:, -1]
    never_lost = ~np.isin(status, ["lost", "gone"]).any(axis=1)

    # ---- per-image numbers
    x0, y0 = geo[0]["x"][ids], geo[0]["y"][ids]
    gap0 = None
    rows, profile, totals = [], [], []
    for k in range(K):
        xk, yk = geo[k]["x"][ids], geo[k]["y"][ids]
        h = edge_extent(y0, yk)
        w = edge_extent(x0, xk)
        prof, depth = layer_strains(y0, yk, N_LAYERS)
        profile.append(prof)
        totals.append(h)
        gap = plate_gap(cv2.cvtColor(steps[k]["rgb"], cv2.COLOR_RGB2GRAY), steps[k]["footprint"])
        if k == 0:
            gap0 = gap
        inner = prof[1:-1]  # leave out the layer touching each wall
        q = [np.mean(prof[i * N_LAYERS // 4:(i + 1) * N_LAYERS // 4]) for i in range(4)]
        rows.append({
            "image": steps[k]["path"].name,
            "applied_pct": 100 * (gap / gap0 - 1) if gap and gap0 else np.nan,
            "plate_gap_mm": gap * f_mm if gap else np.nan,
            "foam_height_pct": 100 * h, "foam_width_pct": 100 * w,
            **{f"strain_q{i + 1}_pct": 100 * v for i, v in enumerate(q)},
            "band_contrast_pts": 100 * (np.max(inner) - np.min(inner)),
            "clean_step_pct": 100 * (status[:, k - 1] == "good").mean() if k else 100.0,
            "lost_step_pct": 100 * np.isin(status[:, k - 1], ["lost", "gone"]).mean() if k else 0.0,
            "clean_so_far_pct": 100 * clean_upto[:, k - 1].mean() if k else 100.0,
        })
    df = pd.DataFrame(rows)
    df.round(3).to_csv(out / "steps.csv", index=False)
    profile = np.array(profile)
    depth_mm = depth * f_mm
    onset = None
    for k in range(K):
        if df["band_contrast_pts"][k] > 10:
            onset = (k + 1, df["foam_height_pct"][k])
            break

    # ---- per-cell table
    recs = []
    for k in range(K):
        g = geo[k]
        st = np.full(len(ids), "start") if k == 0 else status[:, k - 1]
        recs.append(pd.DataFrame({
            "cell": ids, "image": k + 1, "status": st, "clean_so_far": clean_upto[:, k - 1] if k else True,
            "x_" + unit: g["x"][ids] * f_mm, "y_" + unit: g["y"][ids] * f_mm,
            "area_" + unit + "2": g["area"][ids] * f_mm ** 2, "height_" + unit: g["height"][ids] * f_mm,
            "width_" + unit: g["width"][ids] * f_mm, "aspect_ratio": g["ar"][ids], "angle_deg": g["angle"][ids]}))
    pd.concat(recs).round(4).to_csv(out / "cells.csv", index=False)

    # ---- structure of the first image
    L0 = steps[0]["labels"]
    is_cell = np.zeros(L0.max() + 1, bool)
    is_cell[ids] = True
    neigh, is_edge = neighbour_info(L0, is_cell)
    inner_ids = ids[~is_edge[ids]]
    d0 = 2 * np.sqrt(geo[0]["area"][inner_ids] / np.pi) * f_mm
    an = fa.anisotropy_summary(geo[0]["length"][inner_ids], geo[0]["short"][inner_ids], geo[0]["angle"][inner_ids],
                               geo[0]["area"][inner_ids])
    struct = {"cells": len(ids), "diam_med": np.median(d0), "diam_p10": np.percentile(d0, 10),
              "diam_p90": np.percentile(d0, 90), "ar_med": np.median(geo[0]["ar"][inner_ids]),
              "neighbours": np.mean([len(neigh.get(int(i), ())) for i in inner_ids]),
              "DA": an["degree_of_anisotropy"], "alignment": an["alignment"], "direction": an["direction_deg"],
              "clean_all_pct": 100 * clean_all.mean(), "never_lost_pct": 100 * never_lost.mean()}
    pd.DataFrame({"cell": inner_ids, "diameter_" + unit: d0, "area_" + unit + "2": geo[0]["area"][inner_ids] * f_mm ** 2,
                  "aspect_ratio": geo[0]["ar"][inner_ids], "angle_deg": geo[0]["angle"][inner_ids],
                  "neighbours": [len(neigh.get(int(i), ())) for i in inner_ids]}).round(4).to_csv(
        out / "structure.csv", index=False)

    # ---- figures
    figs = {"compression": out / "fig_compression.png", "profile": out / "fig_strain_profile.png",
            "maps": out / "fig_strain_maps.png", "cells": out / "fig_cells.png"}
    fig_compression(df, figs["compression"])
    fig_strain_profile(profile, depth_mm, totals, unit, figs["profile"])
    picks = sorted({max(1, K // 3), max(1, 2 * K // 3), K - 1})
    spacing = 2.5 * np.median(2 * np.sqrt(geo[0]["area"][ids] / np.pi))
    fields = [(k, strain_field(x0, y0, geo[k]["x"][ids], geo[k]["y"][ids], steps[0]["footprint"], spacing))
              for k in picks]
    fig_strain_maps(fields, totals, f_mm, unit, figs["maps"])
    # cells: the last image where at least 25% of the cells are still clean (enough for statistics)
    share = clean_upto.mean(axis=0)
    kc = int(np.flatnonzero(share >= 0.25)[-1]) + 1 if (share >= 0.25).any() else 1
    ylo, yhi = np.percentile(y0, 0.5), np.percentile(y0, 99.5)
    depth_rel = np.zeros(nmax)
    depth_rel[ids] = np.clip((y0 - ylo) / (yhi - ylo), 0, 1)
    clean_k = np.zeros(nmax, bool)
    clean_k[ids] = clean_upto[:, kc - 1]
    cellstats = fig_cells(geo[0], geo[kc], clean_k, depth_rel, kc, totals[kc], figs["cells"])
    cellstats["k"] = kc

    lines = summary_page(name, df, struct, cellstats, onset, figs, out / "summary.png", unit)
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if not args.no_video:
        print("rendering the video...")
        write_video(steps, tracked, ids, clean_all, geo, inv, f_mm, unit, [t for t in totals], out / "video.mp4")
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
