"""Plot cached semantic deduplication results (PNG only)."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]; out=root/'V100/semantic_dedup'
fig, axes=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
for ax,name in zip(axes,['SIFT','T2I']):
    d=json.loads((out/f'{name}_cached.json').read_text())
    rows=d['thresholds']; tau=[r['threshold'] for r in rows]
    ax.plot(tau,[r['removal_fraction'] for r in rows],marker='o',label='Cached ranked reference')
    ax.set_title(name); ax.set_xlabel('cosine threshold'); ax.set_ylabel('removal fraction'); ax.grid(alpha=.3); ax.set_ylim(bottom=0)
fig.savefig(out/'REMOVAL_RATE.png',dpi=180); plt.close(fig)
fig, ax=plt.subplots(figsize=(6,4)); names=['SIFT','T2I']; times=[]
for name in names: times.append(json.loads((out/f'{name}_cached.json').read_text())['pairwise_s'])
ax.bar(names,times,color=['#4c78a8','#f58518']); ax.set_ylabel('pairwise time (s)'); ax.set_title('Cached-cluster pairwise time'); ax.grid(axis='y',alpha=.3)
fig.savefig(out/'PAIRWISE_TIME.png',dpi=180); plt.close(fig)
