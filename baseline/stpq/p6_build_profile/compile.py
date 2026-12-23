from .common import *
def main():
 original=read(ROOT/'V100/stpq/fixed_cuvs_partition_ablation/setup/BUILD_COMMAND.json')['command']
 cmd=[];skip=False
 for v in original:
  if skip:skip=False;continue
  if v=='-o':skip=True;continue
  if v.endswith('/bridge.cu'):cmd.extend([str(CODE/'native_bridge.cu'),str(CODE/'partition.cu')])
  else:cmd.append(v)
 cmd.extend(['-o',str(CACHE/'native.so')]);dump(OUT/'BUILD_COMMAND.json',dict(command=cmd,time=time.time()))
 with (OUT/'logs/compile.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
 dump(OUT/'BUILD_BINARY.json',dict(path=str(CACHE/'native.so'),sha256=sha(CACHE/'native.so')))
if __name__=='__main__':main()
