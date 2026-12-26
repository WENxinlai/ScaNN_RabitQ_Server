from .gpu import *
if __name__=='__main__':
    d=sys.argv[1]
    prepare()
    c=load(d)
    dump(OUT/d/'PREFLIGHT.json',dict(uuid=check(),n=c.n,device=torch.cuda.get_device_name(),version=torch.__version__,time=time.time()))
