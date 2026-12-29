#!/bin/bash
set -eu
cd /home/lwx/baseline/stpq/p9_quant_baselines
t=/tmp/lwx_p9_20261228_01
g++ -std=c++20 -march=native -fopenmp -fno-access-control -DNDEBUG -Ofast -ffp-contract=off -fno-finite-math-only -fPIC -shared -I$t/deps/usr/include -I$t/SAQ/saqlib saq.cpp -L$t/deps/usr/lib/x86_64-linux-gnu -lfmt -lglog -lgflags -lpthread -o $t/saq.so
for name in mrq plus;do
 opt=""
 if [[ $name = plus ]]; then opt=-DRESIDUAL_SPLIT;fi
 g++ -std=c++17 -march=native -fopenmp -O3 -DNDEBUG -fPIC -shared $opt -I/usr/include/eigen3 -I$t -I$t/RESQ/include -I$t/RESQ/include/hnswlib mrq.cpp -o $t/$name.so
done
