#!/usr/bin/env python3
"""Buckling onset map from a track_series.py result folder.

The foam (as it was in image 1) is covered with a grid of points 1.25 mm apart. At each point, the local
compression is measured from the median positions of the tracked cells just above and just below it
(a 6 mm wide column, 2.5 mm slabs), so stray cells don't affect it. A point "buckles" at the first
step where it compresses at least 1.5 times faster than the foam as a whole (and by at least 3% of
its own height): it has suddenly gone soft.

Output: one figure with the onset map, how the buckled share of the foam grows with compression, and
three example points (earliest, typical, latest).

Usage:
  python buckling_map.py <track_series results folder> <output.png> "<title>"
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
folder, out, title = sys.argv[1], sys.argv[2], sys.argv[3]
c=pd.read_csv(folder+'/cells.csv'); st=pd.read_csv(folder+'/steps.csv')
first=c[c.image==1].set_index('cell')
K=int(c.image.max()); g=-st.foam_height_pct.to_numpy()/100  # overall compression per image (0..)
ids=first.index.values; x0=first.x_mm.values; y0=first.y_mm.values
Y=np.full((K,len(ids)),np.nan)
for k in range(1,K+1):
    s=c[c.image==k].set_index('cell').y_mm; Y[k-1]=s.reindex(ids).values
RX, RY, G = 3.0, 2.5, 1.25   # mm: half-width of the column, height of the slab above/below, grid step
gx=np.arange(x0.min()+RX/2,x0.max()-RX/2,G); gy=np.arange(y0.min()+RY,y0.max()-RY+1e-9,G)
loc=np.full((K,len(gy),len(gx)),np.nan)
for i,xx in enumerate(gx):
    col=np.abs(x0-xx)<=RX
    for j,yy in enumerate(gy):
        up=col&(y0>=yy-RY)&(y0<yy); dn=col&(y0>=yy)&(y0<yy+RY)
        if up.sum()<8 or dn.sum()<8: continue
        d0=np.median(y0[dn])-np.median(y0[up])
        for k in range(K):
            a_,b_=Y[k,up],Y[k,dn]; a_,b_=a_[~np.isnan(a_)],b_[~np.isnan(b_)]
            if len(a_)<6 or len(b_)<6: continue
            # local compression of the slab between the two groups (median positions: robust to stray cells)
            loc[k,j,i]=np.clip(1-(np.median(b_)-np.median(a_))/d0,-0.2,1.0)
# incremental rates
dg=np.diff(g)
dl=np.diff(loc,axis=0)
ratio=dl/dg[:,None,None]
onset=np.full(loc.shape[1:],np.nan)
for k in range(K-1):
    hit=(ratio[k]>=1.5)&(dl[k]>0.03)&np.isnan(onset)
    onset[hit]=100*g[k+1]
never=np.isnan(onset)&~np.isnan(loc[-1])
# figure
ext=[gx[0]-G/2,gx[-1]+G/2,gy[-1]+G/2,gy[0]-G/2]
fig=plt.figure(figsize=(17,7.5),dpi=125)
a0=fig.add_axes([0.04,0.10,0.40,0.78])
cm=plt.get_cmap('plasma').copy(); cm.set_bad('#cccccc')
show=np.where(never,np.nan,onset)
im=a0.imshow(show,cmap=cm,extent=ext,vmin=np.nanmin(show),vmax=np.nanmax(show),interpolation='nearest')
a0.imshow(np.where(never,1,np.nan),cmap='Greys',vmin=0,vmax=3,extent=ext,interpolation='nearest')
a0.set_aspect('equal'); a0.set_xlabel('mm'); a0.set_ylabel('mm (foam as in image 1; top plate at the top)')
cb=fig.colorbar(im,ax=a0,fraction=0.04,pad=0.02); cb.set_label('overall compression when this spot starts to buckle [%]\n(dark = early, yellow = late; grey = did not buckle by the end)')
a0.set_title('Where the foam starts to buckle first',loc='left',fontsize=12)
# fraction buckled vs compression
a1=fig.add_axes([0.55,0.57,0.42,0.31])
valid=~np.isnan(loc[-1]); tot=valid.sum()
frac=[100*np.sum((onset<=100*gk+1e-9)&valid)/tot for gk in g]
a1.plot(100*g,frac,'o-',color='#c4302f',lw=2)
a1.set_xlabel('overall compression [%]'); a1.set_ylabel('share of the foam\nthat has buckled [%]'); a1.grid(alpha=.3)
a1.set_title('How buckling spreads',loc='left',fontsize=11)
# example spots
a2=fig.add_axes([0.55,0.10,0.42,0.33])
fin=onset[valid]; qs=np.nanpercentile(fin,[5,50,95]) if np.isfinite(fin).any() else []
picks=[]
for q,lab,col in zip(qs,['earliest','typical','latest'],['#3b0f70','#de4968','#f9b641']):
    jj,ii=np.unravel_index(np.nanargmin(np.abs(np.where(valid,onset,np.nan)-q)),onset.shape)
    a2.plot(100*g,100*loc[:,jj,ii],'o-',color=col,lw=2,ms=4,label=f'{lab} spot (buckles at {onset[jj,ii]:.0f}%)')
a2.plot(100*g,100*g,'k--',lw=1.3,label='whole foam')
a2.set_xlabel('overall compression [%]'); a2.set_ylabel('local compression [%]'); a2.grid(alpha=.3); a2.legend(fontsize=8.5,frameon=False)
a2.set_title('Examples: a spot "buckles" when it suddenly compresses much faster than the whole foam',loc='left',fontsize=10)
fig.suptitle(title,x=0.04,ha='left',fontsize=14,weight='bold')
fig.savefig(out)
print('onset percentiles 10/50/90:',np.nanpercentile(onset[valid],[10,50,90]).round(1),' never:',round(100*never.sum()/tot,1),'%')
print('share buckled per image:',[round(f) for f in frac])
# onset vs depth
rows=np.nanmedian(np.where(valid,onset,np.nan),axis=1)
print('median onset by depth (top->bottom):',' '.join(f'{v:.0f}' for v in rows[::max(1,len(rows)//10)]))
