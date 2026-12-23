from .bench import *
def main(ds):
    w=locked('WINNER')['winner']
    inp=inputs(ds)
    allv=VERS+[NATIVE]
    last=list(dict.fromkeys(['V0','V1','V5S',w,NATIVE]))
    bench(inp,'FORMAL',dict(A=allv,B=allv,C=last,D0=['V5S',NATIVE]))
    profile(inp,allv,'A','PROFILE_A')
    profile(inp,allv,'B','PROFILE_B')
    profile(inp,last,'C','PROFILE_C')
if __name__=='__main__':execute('formal',main)
