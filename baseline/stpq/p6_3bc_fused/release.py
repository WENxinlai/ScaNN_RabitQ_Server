from .common import *
def main():
    pids=[read(p)['pid'] for p in (OUT/'logs').glob('*.json')]
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True)
    remaining=[int(x.split(',')[0]) for x in raw.splitlines() if x.strip() and int(x.split(',')[0]) in pids]
    print('Remaining worker PIDs',remaining)
    assert not remaining
    import torch,platform,re
    def info(*cmd):
        return subprocess.check_output(cmd,text=True).strip()
    compiled=(CACHE/'compile.log').read_text()
    spills=re.findall(r'(\d+) bytes spill stores, (\d+) bytes spill loads',compiled)
    gpu=info('nvidia-smi','--query-gpu=uuid,name,memory.used,driver_version','--format=csv')
    print(gpu)
    dump(OUT/'ENVIRONMENT.json',dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
        nvcc=info(str(PY.parent/'nvcc'),'--version'),nsys=info('nsys','--version'),gpu_end=gpu,
        compile_log_sha=sha(CACHE/'compile.log'),compilations=len(spills),
        spill_bytes=sum(int(v) for pair in spills for v in pair)))
    dump(OUT/'RELEASE.json',dict(launched=pids,remaining=remaining,time=time.time()))
if __name__=='__main__':main()
