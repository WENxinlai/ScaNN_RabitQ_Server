"""Canonical, context-aware method identities for current project figures.

Okabe-Ito has eight colors: more than eight methods use distinct marker/hatch/
line combinations, never invented 'colorblind-safe' extra palette colors.
Unknown internal identifiers fail rather than leaking into paper figures.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class MethodStyle:
    label: str
    color: str
    marker: str
    hatch: str
    line: str = '-'
    emphasis: bool = False

BLUE='#0072B2';ORANGE='#E69F00';GREEN='#009E73';SKY='#56B4E9'
RED='#D55E00';PURPLE='#CC79A7';YELLOW='#F0E442';BLACK='#000000'
STYLES={
 'ours':MethodStyle('Ours (Spherical + STPQ)',BLUE,'o','',emphasis=True),
 'fp16':MethodStyle('Full FP16 (No Quantization)',ORANGE,'s','//','--'),
 'original':MethodStyle('Legacy (ScaNN + RaBitQ)',PURPLE,'D','xx',':'),
 'emeans_query':MethodStyle('E-means + STPQ',GREEN,'^','\\\\','-.'),
 'rabitq_individual':MethodStyle('cuVS IVF-RaBitQ (individual)',RED,'v','..','--'),
 'rabitq_fast':MethodStyle('cuVS IVF-RaBitQ (fast)',SKY,'P','++',':'),
 'flat':MethodStyle('cuVS IVF-Flat',YELLOW,'X','oo','-.'),
 'pq':MethodStyle('cuVS IVF-PQ',BLACK,'*','**','--'),
 'cagra':MethodStyle('CAGRA',GREEN,'>','--',':'),
 'spherical_f1':MethodStyle('Spherical K-Means (Ours, frac=1)',BLUE,'o','',emphasis=True),
 'spherical_f05':MethodStyle('Spherical K-Means (Ours, frac=0.5)',SKY,'s','//',emphasis=True),
 'faiss_f1':MethodStyle('Faiss GPU Spherical (frac=1)',ORANGE,'^','\\\\'),
 'faiss_f05':MethodStyle('Faiss GPU Spherical (frac=0.5)',YELLOW,'v','..'),
 'balanced':MethodStyle('cuVS Balanced / Hierarchical',GREEN,'D','xx'),
 'ordinary':MethodStyle('Ordinary K-Means (GPU)',BLACK,'P','++'),
 'cg3':MethodStyle('ScaNN CG3 (15 warm + 3 refine)',PURPLE,'X','oo'),
 'emeans_partition':MethodStyle('E-means (GPU)',RED,'*','--'),
 'full_scann':MethodStyle('Full GPU-ScaNN (Cholesky)',BLACK,'h','**'),
 'spherical_100':MethodStyle('Spherical K-Means (Ours, up to 100 iterations)',SKY,'d','OO'),
 'warm_only':MethodStyle('Spherical warm-start only + AVQ assignment',BLUE,'p','///'),
 'stpq':MethodStyle('STPQ',BLUE,'o','',emphasis=True),
 'rabitq':MethodStyle('TCR-RaBitQ (8-bit)',PURPLE,'D','xx',':'),
 'fp16_tiled':MethodStyle('Full FP16 (No Quantization, K-tiled)',GREEN,'^','\\\\','-.'),
 'nemo':MethodStyle('NeMo Curator (cached partitions)',RED,'v','..','--'),
 'semhash':MethodStyle('SemHash (CPU USearch)',GREEN,'^','\\\\','-.'),
}
PARTITION_ORDER=['spherical_f1','spherical_f05','faiss_f1','faiss_f05','balanced','ordinary','cg3','emeans']
QUERY_ORDER=['ours','fp16','original','emeans','rabitq_individual','rabitq_fast','flat','pq','cagra']

def style(method,context='query',dataset=None):
    key='emeans_'+('partition' if context=='partition' else 'query') if method=='emeans' else method
    if key=='spherical':key='spherical_100'
    s=STYLES[key]
    if dataset=='SIFT' and context!='partition' and method in ('ours','emeans'):
        from dataclasses import replace
        return replace(s,label='Ours (Spherical + FP16 fallback)' if method=='ours' else 'E-means + FP16 fallback')
    return s

def line_kwargs(method,context='query',dataset=None):
    s=style(method,context,dataset)
    return dict(label=s.label,color=s.color,marker=s.marker,linestyle=s.line,
                linewidth=2.2 if s.emphasis else 1.6,markersize=4,markerfacecolor='white')

def bar_kwargs(method,context='partition',dataset=None):
    s=style(method,context,dataset)
    return dict(facecolor=s.color,hatch=s.hatch,edgecolor='black',linewidth=2.2 if s.emphasis else .8)

def frontier(rows,recall='recall',qps='qps'):
    """Strict measured Pareto frontier; collapse identical metric pairs."""
    chosen={}
    for r in rows:
        if not any(s[recall]>=r[recall] and s[qps]>=r[qps] and
                   (s[recall]>r[recall] or s[qps]>r[qps]) for s in rows):
            chosen.setdefault((r[recall],r[qps]),r)
    return sorted(chosen.values(),key=lambda r:r[recall])
