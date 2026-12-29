"""Create temporary, version-checked measurement seams. No vendor checkout edits."""
from common import *
import subprocess
for k,rev in load('LOCK.json')['versions'].items():
    assert subprocess.check_output(['git','-C',str(tmp/k),'rev-parse','HEAD'],text=True).strip()==rev
    subprocess.run(['git','-C',str(tmp/k),'diff','--exit-code','HEAD'],check=True)
s=(tmp/'RESQ/include/ivf_res.h').read_text()
p=s.index('    packed_start = new uint64_t[C];',s.index('::load('))
q=s.index('    input.close();',p)
s=s.replace('    void load(char *filename);','''    void load(char *filename);
    void ready(){
        u=new float[B];std::fill_n(u,B,0.5f);
        fac=new Factor[N];
''' +s[p:q]+'\n    }')
s=s.replace('std::partial_sort(centroid_dist, centroid_dist + nprobe, centroid_dist + numC);','''if (allowed) {
        nprobe=0;
        for(size_t i=0;i<C;i++)if(allowed[i])centroid_dist[nprobe++]=centroid_dist[i];
    } else std::partial_sort(centroid_dist, centroid_dist + nprobe, centroid_dist + numC);''')
# Track the current original ID cursor even when the pruning condition is false.
needle='*ptr_low_dist = tmp_dist - error_bound;'
assert s.count(needle)>=4
s=s.replace(needle,'if (scores) scores[id[i]]=tmp_dist; '+needle)
# constructor path allocates new[]; release missing packed and split buffers externally.
s=s.replace('std::free(binary_code);','delete[] binary_code;').replace('std::free(centroid);','delete[] centroid;')
(tmp/'p9_mrq.h').write_text(s)
