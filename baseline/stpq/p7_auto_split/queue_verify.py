from .launch import *
if __name__=='__main__':
    locked('SELECTOR_LOCK')
    pending=set(DATASETS)
    while pending:
        ready=[d for d in pending if (OUT/d/'build.done').exists()]
        for ds in ready:
            pending.remove(ds)
            subprocess.Popen([str(PY),'-B','-m','baseline.stpq.p7_auto_split.launch','verify',ds])
        if pending:time.sleep(10)
    while True:
        try:os.wait()
        except ChildProcessError:break
