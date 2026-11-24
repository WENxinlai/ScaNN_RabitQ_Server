"""Derive auditable FP16 controls from the three accepted scan kernels.

Only candidate load/type and scoring change. Tile expansion, shared layout,
query sharing, WMMA, prefetch, local top-10 and output layout are retained.
Run explicitly before compilation; never modifies production sources.
"""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'query_kernels'
FILES = {'layout': 'layout_v6.cu', 'prefetch': 'prefetch_v8.cu', 'twowarp': 'twowarp_v9.cu'}


def transform(s):
    assert s.count('float final_score = c_score +') == 1
    s = s.replace('const uint8_t* __restrict__ cluster_codes', 'const half* __restrict__ cluster_codes')
    s = s.replace('torch::kUInt8', 'torch::kFloat16').replace('contiguous CUDA uint8', 'contiguous CUDA half')
    s = s.replace('codes.data_ptr<uint8_t>()', 'reinterpret_cast<half*>(codes.data_ptr())')
    s = s.replace('float final_score = c_score + __half2float(scales[global_c_offset]) * (dot - __half2float(b_q)) * __half2float(norms[global_c_offset]);', 'float final_score = dot; // Direct normalized-vector FP16 dot, FP32 accumulation.')
    s = s.replace('                float c_score = coarse_scores[q_task_start + q_base + local_q_idx];\n', '')
    s = s.replace('                half b_q = query_bias[global_q_id];\n', '')
    s = s.replace('scales.numel()==codes.size(0) && norms.numel()==codes.size(0) && original_ids.numel()==codes.size(0) && bias.numel()==nq', 'original_ids.numel()==codes.size(0)')
    # Four candidate components per load: uint8x4 -> FP16x4 (64 bits).
    s = s.replace('unsigned int packed[', 'unsigned long long packed[')
    s = s.replace('const unsigned int v=packed[j];', 'const unsigned long long v=packed[j];')
    s = s.replace('unsigned int v=row<current_c_batch', 'unsigned long long v=row<current_c_batch')
    s = s.replace('reinterpret_cast<const unsigned int*>(cluster_codes', 'reinterpret_cast<const unsigned long long*>(cluster_codes')
    s = s.replace('const unsigned int* ptr=reinterpret_cast<const unsigned long long*>', 'const unsigned long long* ptr=reinterpret_cast<const unsigned long long*>')
    s = s.replace('ld.global.u32 %0, [%1];\" : \"=r\"', 'ld.global.u64 %0, [%1];\" : \"=l\"')
    s = s.replace('reinterpret_cast<half2*>(smem_vectors+dst)[0]=__floats2half2_rn(float(v&255),float((v>>8)&255));\n                reinterpret_cast<half2*>(smem_vectors+dst)[1]=__floats2half2_rn(float((v>>16)&255),float(v>>24));', '*reinterpret_cast<unsigned long long*>(smem_vectors+dst)=v;')
    assert '__floats2half2_rn(float(v&255)' not in s
    assert 'float final_score = dot;' in s
    return '// Generated FP16 control; see generate.py and DERIVATION.json.\n' + s


def main():
    manifest = {}
    for name, source in FILES.items():
        original = (SOURCE / source).read_text()
        output = HERE / (name + '_fp16.cu')
        output.write_text(transform(original))
        manifest[name] = dict(source=str(SOURCE/source), source_sha256=hashlib.sha256(original.encode()).hexdigest(),
                              output_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    (HERE/'bindings.cpp').write_text((SOURCE/'layout_bindings.cpp').read_text())
    (HERE/'DERIVATION.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
