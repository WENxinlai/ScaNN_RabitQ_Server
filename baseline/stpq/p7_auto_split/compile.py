from .common import *
def generate():
    CACHE.mkdir(exist_ok=True,parents=True)
    source=(CODE.parent/'p6_3bc_fused/encoder.cu').read_text()
    s=source[:source.index('#define CASE')]+source[source.index('#define HEAD'):source.index(' HEAD(64)')]
    s+=' '.join('HEAD(%d)'%d for d in range(32,257,32))+'\n'
    for b,d in itertools.product((8,4),range(32,1473,32)):
        s+=f' if(d=={d} && bits=={b} && w==1){{STRATEGY({d},{b},1,0)}}\n'
    (CACHE/'v5g.cu').write_text(s+'return -1;\n}\n')
    subprocess.run(['nvcc','-arch=sm_70','-O3','--fmad=false','--prec-div=true','--prec-sqrt=true','-Xcompiler','-fPIC','-shared',str(CACHE/'v5g.cu'),'-o',str(CACHE/'encoder.so')],check=True)
if __name__=='__main__':generate()
