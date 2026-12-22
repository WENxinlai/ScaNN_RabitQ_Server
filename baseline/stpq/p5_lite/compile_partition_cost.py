from .common import *
import subprocess
def main():
    original=read(ROOT/'V100/stpq/fixed_cuvs_partition_ablation/setup/BUILD_COMMAND.json')['command']
    command=[];skip=False
    for value in original:
        if skip:skip=False;continue
        if value=='-o':skip=True;continue
        if value.endswith('.cu'):continue
        command.append(value)
    binary=CACHE/'partition_cost.so'
    position=next(i for i,v in enumerate(command) if v.endswith('.a'))
    command.insert(position,str(CODE/'partition_cost.cu'))
    command += ['-o',str(binary)]
    dump(OUT/'PARTITION_COST_BUILD.json',dict(time=time.time(),command=command,
        source_sha256=sha(CODE/'partition_cost.cu'),purpose='Already approved independent partition/PCA cost diagnostic; no selection or formal index input replaced'))
    with (OUT/'logs/partition_cost_compile.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    dump(OUT/'PARTITION_COST_BINARY.json',dict(path=str(binary),sha256=sha(binary)))
if __name__=='__main__':main()
