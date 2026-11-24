"""Read-only NVML access, avoiding extra pip/environment changes."""
import ctypes as C


class Process(C.Structure):
    _fields_=[('pid',C.c_uint),('memory',C.c_ulonglong),('gpu_instance',C.c_uint),('compute_instance',C.c_uint)]


class Util(C.Structure):
    _fields_=[('gpu',C.c_uint),('memory',C.c_uint)]


class Memory(C.Structure):
    _fields_=[('total',C.c_ulonglong),('free',C.c_ulonglong),('used',C.c_ulonglong)]


class NVML:
    def __init__(self):
        self.lib=C.CDLL('libnvidia-ml.so.1'); self.check(self.lib.nvmlInit_v2())
        n=C.c_uint(); self.check(self.lib.nvmlDeviceGetCount_v2(C.byref(n)))
        self.handles=[]
        for i in range(n.value):
            h=C.c_void_p(); self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(i,C.byref(h)))
            self.handles.append(h)

    @staticmethod
    def check(rc):
        if rc: raise RuntimeError(f'NVML error {rc}')

    def state(self,index):
        h=self.handles[index]; count=C.c_uint(256); processes=(Process*256)()
        self.check(self.lib.nvmlDeviceGetComputeRunningProcesses_v2(h,C.byref(count),processes))
        u=Util(); self.check(self.lib.nvmlDeviceGetUtilizationRates(h,C.byref(u)))
        m=Memory(); self.check(self.lib.nvmlDeviceGetMemoryInfo(h,C.byref(m)))
        uuid=C.create_string_buffer(96); self.check(self.lib.nvmlDeviceGetUUID(h,uuid,96))
        return dict(index=index,uuid=uuid.value.decode(),utilization=u.gpu,memory_used=m.used,memory_free=m.free,
            processes=[dict(pid=p.pid,bytes=None if p.memory==2**64-1 else p.memory) for p in processes[:count.value]])

    def idle(self,index):
        s=self.state(index)
        return not s['processes'] and s['utilization']<=5 and s['memory_used']<1024**3
