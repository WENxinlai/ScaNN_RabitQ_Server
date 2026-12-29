#!/bin/bash
# Rebuild under /tmp only. Requires existing TCR + Debian 12 compiler, Eigen, OpenMP and numactl.
set -euo pipefail
cd /home/lwx
a=baseline/stpq/p9_quant_baselines
t=/tmp/lwx_p9_20261228_01
mkdir -p "$t/deps"
fetch(){
 local url=$1 name=$2 commit=$3
 if ! test -d "$t/$name/.git";then
    git init -q "$t/$name"
    git -C "$t/$name" fetch --depth=1 "$url" "$commit"
    git -C "$t/$name" checkout --detach FETCH_HEAD
 fi
 test "$(git -C "$t/$name" rev-parse HEAD)" = "$commit"
}
fetch https://github.com/howarlii/SAQ.git SAQ 2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52
fetch https://github.com/mingyu-hkustgz/RESQ.git RESQ 79ef6e1d242456a669c093b22814773512186971
while read -r url file bytes hash;do
 url=${url//\'/}
 if [[ ! -f $t/deps/$file ]];then
  curl -fLsS --retry 3 "${url/mirrors.ustc.edu.cn/deb.debian.org}" -o "$t/deps/$file"
 fi
 echo "${hash#SHA256:}  $t/deps/$file" | sha256sum --check -
 dpkg-deb -x "$t/deps/$file" "$t/deps"
done <"$a/deb.txt"
/home/lwx/.conda/envs/TCR/bin/python -m pip install --target "$t/python" --no-deps --only-binary=:all: --no-cache-dir --disable-pip-version-check -i https://pypi.org/simple faiss-cpu==1.10.0 scipy==1.15.3 scikit-learn==1.6.1 joblib==1.5.1 threadpoolctl==3.6.0 pybind11==2.13.6 tqdm==4.67.1 packaging==25.0
bash "$a/run.sh" bridge
bash "$a/compile.sh"
