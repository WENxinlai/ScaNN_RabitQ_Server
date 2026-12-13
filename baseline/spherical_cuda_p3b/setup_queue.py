"""Detached monitored setup: correctness tools, batch selection, then formal queue."""
import json,os,signal,subprocess,threading,time
import pynvml
from .common import *
from .queue import sample,snapshot
from baseline.dedup_extensions.memory import process_tree

def monitored(name,cmd,extra=None):
    pynvml.nvmlInit();h=pynvml.nvmlDeviceGetHandleByUUID(GPU)
    while True:
        pids,mem,util=snapshot(h)
        if not pids and mem<=16*2**20 and util==0:break
        dump(OUT/'SETUP_STATUS.json',dict(status='waiting_for_exclusive_gpu',step=name,pids=pids));time.sleep(10)
    folder=OUT/'setup'/name;folder.mkdir(parents=True,exist_ok=True)
    with (folder/'RUN.log').open('w') as log:
        child=subprocess.Popen(cmd,cwd=ROOT,env={**os.environ,**(extra or {})},stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        stop=threading.Event();t=threading.Thread(target=sample,args=(h,child.pid,folder/'NVML_SAMPLES.csv',stop),daemon=True);t.start()
        while child.poll() is None:
            pids,mem,util=snapshot(h);foreign=set(pids)-process_tree(child.pid)
            with (folder/'GPU_MONITOR.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),pid=child.pid,pids=pids,foreign=sorted(foreign)))+'\n')
            if foreign:os.killpg(child.pid,signal.SIGTERM);child.wait();raise RuntimeError('Foreign GPU process; own job stopped')
            dump(OUT/'SETUP_STATUS.json',dict(status='running',step=name,pid=child.pid));time.sleep(2)
        stop.set();t.join();assert child.returncode==0,(name,child.returncode)
    return folder

def main():
    os.sched_setaffinity(0,{24,25})
    assert json.loads((OUT/'setup/UNIT_TESTS.json').read_text())['status']=='pass'
    assert json.loads((OUT/'setup/TRAINER_TESTS.json').read_text())['status']=='pass'
    assert json.loads((OUT/'setup/PROTOCOL_APPROVAL.json').read_text())['approved']
    # NVIDIA tools are correctness diagnostics, separate from all measurements.
    for tool in ['memcheck','synccheck']:
        monitored(tool,['bash',str(HERE/'sanitize.sh'),tool],{'P3B_TEST_OUTPUT':tool.upper()+'_TESTS.json'})
    monitored('preflight',['bash',str(HERE/'run.sh'),'baseline.spherical_cuda_p3b.preflight'])
    trace=CACHE/'dual_stream_trace'
    monitored('nsys',['nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop','-o',str(trace),'bash',str(HERE/'run.sh'),'baseline.spherical_cuda_p3b.trace_worker'])
    subprocess.run(['nsys','export','--type=sqlite','--output',str(trace)+'.sqlite',str(trace)+'.nsys-rep'],check=True)
    dump(OUT/'SETUP_STATUS.json',dict(status='complete',batch=batch_size()))
    from .queue import main as queue
    queue()

if __name__=='__main__':
    try:main()
    except Exception as e:
        dump(OUT/'SETUP_STATUS.json',dict(status='failed',error=repr(e)));raise
