"""Sample aggregate descendant RSS; shared pages may be counted more than once."""
import json
import os
from pathlib import Path
import threading
import time


def process_tree(root):
    found=set();pending=[root]
    while pending:
        pid=pending.pop()
        if pid in found:continue
        found.add(pid)
        for f in Path(f'/proc/{pid}/task').glob('*/children'):
            try: pending.extend(int(x) for x in f.read_text().split())
            except (FileNotFoundError,ProcessLookupError):pass
    return found


class MemoryMonitor:
    def __init__(self,path):self.path=path;self.stop=threading.Event()
    def __enter__(self):
        def work():
            with self.path.open('x') as f:
                while not self.stop.is_set():
                    rows={}
                    for pid in process_tree(os.getpid()):
                        try:
                            status=Path(f'/proc/{pid}/status').read_text()
                            value=next((int(x.split()[1])*1024 for x in status.splitlines() if x.startswith('VmRSS:')),0)
                            rows[pid]=value
                        except (FileNotFoundError,ProcessLookupError):pass
                    f.write(json.dumps(dict(unix=time.time(),rss_bytes=sum(rows.values()),processes=rows))+'\n');f.flush()
                    self.stop.wait(.5)
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start();return self
    def __exit__(self,*args):self.stop.set();self.thread.join()
