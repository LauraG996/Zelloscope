#!/usr/bin/env python3
"""Buckling onset map from a track_series.py result folder, or a comparison of two.

The foam (as it was in image 1) is covered with a grid of points 1.25 mm apart. At each point, the local
compression is measured from the median positions of the tracked cells just above and just below it
(a 6 mm wide column, 2.5 mm slabs), so stray cells don't affect it. A point "buckles" at the first
step where it compresses at least 1.5 times faster than the foam as a whole (and by at least 3% of
its own height): it has suddenly gone soft.

One series: the onset map, how the buckled share of the foam grows with compression, and three
example points (earliest, typical, latest).

Two series (--compare): both maps side by side on one colour scale, the difference per spot (only
meaningful when both runs are of the same piece, positioned the same way), the buckled share against
compression and the median onset by depth for both.

Usage:
  python buckling_map.py <results folder> <output.png> "<title>"
  python buckling_map.py <results 1> <output.png> "<title>" --compare <results 2> --labels "1st" "2nd"
"""
import argparse
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

RX, RY, G = 3.0, 2.5, 1.25   # mm: half-width of the column, height of the slab above/below, grid step
RATIO, MIN_STEP = 1.5, 0.03


def onset_map(folder):
    c = pd.read_csv(f'{folder}/cells.csv'); st = pd.read_csv(f'{folder}/steps.csv')
    first = c[c.image == 1].set_index('cell')
    K = int(c.image.max()); g = -st.foam_height_pct.to_numpy() / 100
    ids = first.index.values; x0 = first.x_mm.values; y0 = first.y_mm.values
    Y = np.full((K, len(ids)), np.nan)
    for k in range(1, K + 1):
        Y[k - 1] = c[c.image == k].set_index('cell').y_mm.reindex(ids).values
    gx = np.arange(x0.min() + RX / 2, x0.max() - RX / 2, G); gy = np.arange(y0.min() + RY, y0.max() - RY + 1e-9, G)
    loc = np.full((K, len(gy), len(gx)), np.nan)
    for i, xx in enumerate(gx):
        col = np.abs(x0 - xx) <= RX
        for j, yy in enumerate(gy):
            up = col & (y0 >= yy - RY) & (y0 < yy); dn = col & (y0 >= yy) & (y0 < yy + RY)
            if up.sum() < 8 or dn.sum() < 8:
                continue
            d0 = np.median(y0[dn]) - np.median(y0[up])
            for k in range(K):
                a_, b_ = Y[k, up], Y[k, dn]; a_, b_ = a_[~np.isnan(a_)], b_[~np.isnan(b_)]
                if len(a_) < 6 or len(b_) < 6:
                    continue
                loc[k, j, i] = np.clip(1 - (np.median(b_) - np.median(a_)) / d0, -0.2, 1.0)
    dl = np.diff(loc, axis=0); ratio = dl / np.diff(g)[:, None, None]
    onset = np.full(loc.shape[1:], np.nan)
    for k in range(K - 1):
        hit = (ratio[k] >= RATIO) & (dl[k] > MIN_STEP) & np.isnan(onset)
        onset[hit] = 100 * g[k + 1]
    valid = ~np.isnan(loc[-1])
    never = np.isnan(onset) & valid
    share = [100 * np.sum((onset <= 100 * gk + 1e-9) & valid) / valid.sum() for gk in g]
    return dict(gx=gx, gy=gy, loc=loc, onset=onset, never=never, valid=valid, g=g, share=share, x0=x0, y0=y0)


def single(m, out, title):
    gx, gy, g, onset, never, valid, loc = m['gx'], m['gy'], m['g'], m['onset'], m['never'], m['valid'], m['loc']
    ext = [gx[0] - G / 2, gx[-1] + G / 2, gy[-1] + G / 2, gy[0] - G / 2]
    fig = plt.figure(figsize=(17, 7.5), dpi=125)
    a0 = fig.add_axes([0.04, 0.10, 0.40, 0.78])
    cm = plt.get_cmap('plasma').copy(); cm.set_bad('#cccccc')
    show = np.where(never, np.nan, onset)
    im = a0.imshow(show, cmap=cm, extent=ext, vmin=np.nanmin(show), vmax=np.nanmax(show), interpolation='nearest')
    a0.set_aspect('equal'); a0.set_xlabel('mm'); a0.set_ylabel('mm (foam as in image 1; top plate at the top)')
    cb = fig.colorbar(im, ax=a0, fraction=0.04, pad=0.02)
    cb.set_label('overall compression when this spot starts to buckle [%]\n(dark = early, yellow = late; grey = did not buckle by the end)')
    a0.set_title('Where the foam starts to buckle first', loc='left', fontsize=12)
    a1 = fig.add_axes([0.55, 0.57, 0.42, 0.31])
    a1.plot(100 * g, m['share'], 'o-', color='#c4302f', lw=2)
    a1.set_xlabel('overall compression [%]'); a1.set_ylabel('share of the foam\nthat has buckled [%]'); a1.grid(alpha=.3)
    a1.set_title('How buckling spreads', loc='left', fontsize=11)
    a2 = fig.add_axes([0.55, 0.10, 0.42, 0.33])
    fin = onset[valid]
    if np.isfinite(fin).any():
        for q, lab, col in zip(np.nanpercentile(fin, [5, 50, 95]), ['earliest', 'typical', 'latest'],
                               ['#3b0f70', '#de4968', '#f9b641']):
            jj, ii = np.unravel_index(np.nanargmin(np.abs(np.where(valid, onset, np.nan) - q)), onset.shape)
            a2.plot(100 * g, 100 * loc[:, jj, ii], 'o-', color=col, lw=2, ms=4, label=f'{lab} spot (buckles at {onset[jj, ii]:.0f}%)')
    a2.plot(100 * g, 100 * g, 'k--', lw=1.3, label='whole foam')
    a2.set_xlabel('overall compression [%]'); a2.set_ylabel('local compression [%]'); a2.grid(alpha=.3); a2.legend(fontsize=8.5, frameon=False)
    a2.set_title('Examples: a spot "buckles" when it suddenly compresses much faster than the whole foam', loc='left', fontsize=10)
    fig.suptitle(title, x=0.04, ha='left', fontsize=14, weight='bold')
    fig.savefig(out)
    print('onset percentiles 10/50/90:', np.nanpercentile(onset[valid], [10, 50, 90]).round(1), ' never:', round(100 * never.sum() / valid.sum(), 1), '%')


def compare(m1, m2, labels, out, title):
    cols = ['#2a9d55', '#c4302f']
    cm = plt.get_cmap('plasma').copy(); cm.set_bad('#cccccc')
    shows = [np.where(m['never'], np.nan, m['onset']) for m in (m1, m2)]
    vmin = min(np.nanmin(s) for s in shows); vmax = max(np.nanmax(s) for s in shows)
    fig = plt.figure(figsize=(20, 11), dpi=115)
    for j, (m, s, lab) in enumerate(zip((m1, m2), shows, labels)):
        gx, gy = m['gx'], m['gy']
        ax = fig.add_axes([0.03 + j * 0.27, 0.40, 0.25, 0.50])
        im = ax.imshow(s, cmap=cm, vmin=vmin, vmax=vmax, interpolation='nearest',
                       extent=[gx[0] - G / 2, gx[-1] + G / 2, gy[-1] + G / 2, gy[0] - G / 2])
        ax.set_aspect('equal'); ax.set_xlabel('mm')
        if j == 0: ax.set_ylabel('mm (foam as in image 1; top plate at the top)')
        v = m['valid']
        ax.set_title(f'{lab}\nmedian onset {np.nanmedian(m["onset"][v]):.0f}%, never buckled {100 * m["never"].sum() / v.sum():.0f}%',
                     loc='left', fontsize=12, color=cols[j], weight='bold')
    cb = fig.colorbar(im, cax=fig.add_axes([0.555, 0.43, 0.008, 0.44]))
    cb.set_label('overall compression when this spot\nstarts to buckle [%]  (grey = never)')
    # difference on a common grid (same piece: positions in image 1 nearly identical)
    gx = np.arange(max(m1['gx'][0], m2['gx'][0]), min(m1['gx'][-1], m2['gx'][-1]) + 1e-9, G)
    gy = np.arange(max(m1['gy'][0], m2['gy'][0]), min(m1['gy'][-1], m2['gy'][-1]) + 1e-9, G)
    def resample(m, key):
        ix = np.clip(np.round((gx - m['gx'][0]) / G).astype(int), 0, len(m['gx']) - 1)
        iy = np.clip(np.round((gy - m['gy'][0]) / G).astype(int), 0, len(m['gy']) - 1)
        return m[key][np.ix_(iy, ix)]
    o1, o2 = resample(m1, 'onset'), resample(m2, 'onset')
    n1, n2 = resample(m1, 'never'), resample(m2, 'never')
    end1, end2 = 100 * m1['g'][-1] + 5, 100 * m2['g'][-1] + 5     # "never" counted as just after the end
    d = np.where(n2, end2, o2) - np.where(n1, end1, o1)
    d[(n1 & n2) | np.isnan(np.where(n1, end1, o1)) | np.isnan(np.where(n2, end2, o2))] = np.nan
    ax = fig.add_axes([0.63, 0.40, 0.25, 0.50])
    lim = np.nanpercentile(np.abs(d), 95)
    im2 = ax.imshow(d, cmap='RdBu', vmin=-lim, vmax=lim, interpolation='nearest',
                    extent=[gx[0] - G / 2, gx[-1] + G / 2, gy[-1] + G / 2, gy[0] - G / 2])
    ax.set_aspect('equal'); ax.set_xlabel('mm')
    ax.set_title(f'Difference: {labels[1]} − {labels[0]}\nred = buckles earlier now ({100 * np.nanmean(d < 0):.0f}% of the foam), blue = later',
                 loc='left', fontsize=12)
    cb2 = fig.colorbar(im2, cax=fig.add_axes([0.89, 0.43, 0.008, 0.44]))
    cb2.set_label('change in onset [percentage points]\n(negative = earlier)')
    # spreading
    a1 = fig.add_axes([0.05, 0.06, 0.40, 0.26])
    for m, lab, c in zip((m1, m2), labels, cols):
        a1.plot(100 * m['g'], m['share'], 'o-', color=c, lw=2.2, label=lab)
    a1.set_xlabel('overall compression [%]'); a1.set_ylabel('share of the foam\nthat has buckled [%]')
    a1.set_title('How buckling spreads', loc='left', fontsize=11); a1.grid(alpha=.3); a1.legend(fontsize=10, frameon=False)
    # onset by depth
    a2 = fig.add_axes([0.55, 0.06, 0.40, 0.26])
    for m, lab, c in zip((m1, m2), labels, cols):
        on = np.where(m['valid'], np.where(m['never'], 100 * m['g'][-1] + 5, m['onset']), np.nan)
        depth = (m['gy'] - m['gy'][0]) / (m['gy'][-1] - m['gy'][0])
        a2.plot(depth, np.nanmedian(on, axis=1), 'o-', color=c, lw=2.2, ms=4, label=lab)
    a2.set_xlabel('position in the foam at the start (0 = top plate, 1 = bottom plate)')
    a2.set_ylabel('median onset [%]\n(lower = buckles earlier)')
    a2.set_title('When each layer buckles', loc='left', fontsize=11); a2.grid(alpha=.3); a2.legend(fontsize=10, frameon=False)
    fig.suptitle(title, x=0.03, ha='left', fontsize=15, weight='bold')
    fig.savefig(out)
    for m, lab in zip((m1, m2), labels):
        v = m['valid']
        print(f'{lab}: onset 10/50/90 {np.nanpercentile(m["onset"][v], [10, 50, 90]).round(1)}, never {100 * m["never"].sum() / v.sum():.0f}%')
    print(f'spots buckling earlier in {labels[1]}: {100 * np.nanmean(d < 0):.0f}%, later: {100 * np.nanmean(d > 0):.0f}%, '
          f'median change {np.nanmedian(d):+.1f} points')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results'); ap.add_argument('out'); ap.add_argument('title')
    ap.add_argument('--compare', default=None, metavar='RESULTS2')
    ap.add_argument('--labels', nargs=2, default=['series 1', 'series 2'])
    a = ap.parse_args()
    m1 = onset_map(a.results)
    if a.compare:
        compare(m1, onset_map(a.compare), a.labels, a.out, a.title)
    else:
        single(m1, a.out, a.title)


if __name__ == '__main__':
    main()
