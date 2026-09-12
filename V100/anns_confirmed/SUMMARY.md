# Approved ANNS measured operating points

Fastest measured valid point meeting each threshold; actual recalls differ. No numerical interpolation. Values may exceed the plot viewport.

| Dataset | Batch | Method | Target | Actual recall | QPS | Parameters |
|---|---:|---|---:|---:|---:|---|
| SIFT | 1000 | Ours (AVQ + RaBitQ) | 0.85 | 0.88780 | 294,415 | `{"top_c": 16}` |
| SIFT | 1000 | Ours (AVQ + RaBitQ) | 0.90 | 0.92560 | 287,024 | `{"top_c": 24}` |
| SIFT | 1000 | Ours (AVQ + RaBitQ) | 0.95 | 0.97130 | 214,922 | `{"top_c": 56}` |
| SIFT | 1000 | Ours (AVQ + RaBitQ) | 0.97 | 0.97130 | 214,922 | `{"top_c": 56}` |
| SIFT | 1000 | Ours (AVQ + RaBitQ) | 0.99 | not reached | — | — |
| SIFT | 1000 | cuVS CAGRA | 0.85 | 0.87010 | 1,667,141 | `{"itopk_size": 32, "max_iterations": 28, "search_width": 1}` |
| SIFT | 1000 | cuVS CAGRA | 0.90 | 0.91750 | 1,328,173 | `{"itopk_size": 32, "max_iterations": 0, "search_width": 1}` |
| SIFT | 1000 | cuVS CAGRA | 0.95 | 0.96360 | 894,980 | `{"itopk_size": 64, "max_iterations": 56, "search_width": 1}` |
| SIFT | 1000 | cuVS CAGRA | 0.97 | 0.97230 | 796,477 | `{"itopk_size": 128, "max_iterations": 64, "search_width": 1}` |
| SIFT | 1000 | cuVS CAGRA | 0.99 | 0.99090 | 464,746 | `{"itopk_size": 128, "max_iterations": 112, "search_width": 1}` |
| SIFT | 1000 | GGNN | 0.85 | 0.90590 | 282,804 | `{"tau_query": 0.6, "max_iterations": 40}` |
| SIFT | 1000 | GGNN | 0.90 | 0.90590 | 282,804 | `{"tau_query": 0.6, "max_iterations": 40}` |
| SIFT | 1000 | GGNN | 0.95 | 0.95950 | 214,090 | `{"tau_query": 0.6, "max_iterations": 80}` |
| SIFT | 1000 | GGNN | 0.97 | 0.97300 | 170,009 | `{"tau_query": 0.6, "max_iterations": 112}` |
| SIFT | 1000 | GGNN | 0.99 | 0.99660 | 57,606 | `{"tau_query": 2.0, "max_iterations": 400}` |
| SIFT | 10000 | Ours (AVQ + RaBitQ) | 0.85 | 0.89445 | 866,982 | `{"top_c": 16}` |
| SIFT | 10000 | Ours (AVQ + RaBitQ) | 0.90 | 0.91580 | 699,344 | `{"top_c": 20}` |
| SIFT | 10000 | Ours (AVQ + RaBitQ) | 0.95 | 0.96035 | 443,570 | `{"top_c": 40}` |
| SIFT | 10000 | Ours (AVQ + RaBitQ) | 0.97 | 0.97143 | 343,863 | `{"top_c": 56}` |
| SIFT | 10000 | Ours (AVQ + RaBitQ) | 0.99 | not reached | — | — |
| SIFT | 10000 | cuVS CAGRA | 0.85 | 0.85851 | 2,320,270 | `{"itopk_size": 32, "max_iterations": 24, "search_width": 1}` |
| SIFT | 10000 | cuVS CAGRA | 0.90 | 0.91066 | 1,844,841 | `{"itopk_size": 32, "max_iterations": 32, "search_width": 1}` |
| SIFT | 10000 | cuVS CAGRA | 0.95 | 0.95702 | 1,217,076 | `{"itopk_size": 128, "max_iterations": 48, "search_width": 1}` |
| SIFT | 10000 | cuVS CAGRA | 0.97 | 0.97312 | 925,803 | `{"itopk_size": 64, "max_iterations": 32, "search_width": 2}` |
| SIFT | 10000 | cuVS CAGRA | 0.99 | 0.99235 | 515,608 | `{"itopk_size": 128, "max_iterations": 112, "search_width": 1}` |
| SIFT | 10000 | GGNN | 0.85 | 0.91613 | 792,835 | `{"tau_query": 0.6, "max_iterations": 40}` |
| SIFT | 10000 | GGNN | 0.90 | 0.91613 | 792,835 | `{"tau_query": 0.6, "max_iterations": 40}` |
| SIFT | 10000 | GGNN | 0.95 | 0.95354 | 599,351 | `{"tau_query": 0.6, "max_iterations": 64}` |
| SIFT | 10000 | GGNN | 0.97 | 0.97008 | 564,865 | `{"tau_query": 0.6, "max_iterations": 96}` |
| SIFT | 10000 | GGNN | 0.99 | 0.99580 | 161,148 | `{"tau_query": 0.8, "max_iterations": 400}` |
| T2I | 1000 | Ours (AVQ + RaBitQ) | 0.85 | 0.88020 | 168,762 | `{"top_c": 16}` |
| T2I | 1000 | Ours (AVQ + RaBitQ) | 0.90 | 0.90880 | 159,857 | `{"top_c": 24}` |
| T2I | 1000 | Ours (AVQ + RaBitQ) | 0.95 | 0.95180 | 141,065 | `{"top_c": 48}` |
| T2I | 1000 | Ours (AVQ + RaBitQ) | 0.97 | 0.97330 | 97,689 | `{"top_c": 112}` |
| T2I | 1000 | Ours (AVQ + RaBitQ) | 0.99 | not reached | — | — |
| T2I | 1000 | cuVS CAGRA | 0.85 | 0.85380 | 637,910 | `{"itopk_size": 128, "max_iterations": 48, "search_width": 1}` |
| T2I | 1000 | cuVS CAGRA | 0.90 | 0.90000 | 465,412 | `{"itopk_size": 128, "max_iterations": 72, "search_width": 1}` |
| T2I | 1000 | cuVS CAGRA | 0.95 | 0.95060 | 217,609 | `{"itopk_size": 128, "max_iterations": 48, "search_width": 4}` |
| T2I | 1000 | cuVS CAGRA | 0.97 | 0.97300 | 137,276 | `{"itopk_size": 256, "max_iterations": 0, "search_width": 4}` |
| T2I | 1000 | cuVS CAGRA | 0.99 | 0.99830 | 26,376 | `{"itopk_size": 1024, "max_iterations": 0, "search_width": 1}` |
| T2I | 1000 | GGNN | 0.85 | 0.85290 | 152,386 | `{"tau_query": 0.6, "max_iterations": 112}` |
| T2I | 1000 | GGNN | 0.90 | 0.90820 | 91,903 | `{"tau_query": 0.6, "max_iterations": 224}` |
| T2I | 1000 | GGNN | 0.95 | 0.95310 | 39,101 | `{"tau_query": 0.6, "max_iterations": 550}` |
| T2I | 1000 | GGNN | 0.97 | 0.97110 | 25,868 | `{"tau_query": 0.6, "max_iterations": 850}` |
| T2I | 1000 | GGNN | 0.99 | not reached | — | — |
| T2I | 10000 | Ours (AVQ + RaBitQ) | 0.85 | 0.87772 | 645,187 | `{"top_c": 16}` |
| T2I | 10000 | Ours (AVQ + RaBitQ) | 0.90 | 0.91106 | 472,916 | `{"top_c": 24}` |
| T2I | 10000 | Ours (AVQ + RaBitQ) | 0.95 | 0.95594 | 230,478 | `{"top_c": 56}` |
| T2I | 10000 | Ours (AVQ + RaBitQ) | 0.97 | 0.97192 | 144,618 | `{"top_c": 96}` |
| T2I | 10000 | Ours (AVQ + RaBitQ) | 0.99 | not reached | — | — |
| T2I | 10000 | cuVS CAGRA | 0.85 | 0.87260 | 566,145 | `{"itopk_size": 64, "max_iterations": 64, "search_width": 1}` |
| T2I | 10000 | cuVS CAGRA | 0.90 | 0.90737 | 448,064 | `{"itopk_size": 64, "max_iterations": 64, "search_width": 4}` |
| T2I | 10000 | cuVS CAGRA | 0.95 | 0.95803 | 134,768 | `{"itopk_size": 512, "max_iterations": 192, "search_width": 1}` |
| T2I | 10000 | cuVS CAGRA | 0.97 | 0.97089 | 129,845 | `{"itopk_size": 256, "max_iterations": 0, "search_width": 2}` |
| T2I | 10000 | cuVS CAGRA | 0.99 | 0.99826 | 24,140 | `{"itopk_size": 1024, "max_iterations": 0, "search_width": 2}` |
| T2I | 10000 | GGNN | 0.85 | 0.86000 | 233,395 | `{"tau_query": 0.6, "max_iterations": 128}` |
| T2I | 10000 | GGNN | 0.90 | 0.90525 | 137,941 | `{"tau_query": 0.6, "max_iterations": 224}` |
| T2I | 10000 | GGNN | 0.95 | 0.95644 | 50,850 | `{"tau_query": 0.6, "max_iterations": 550}` |
| T2I | 10000 | GGNN | 0.97 | 0.97247 | 35,591 | `{"tau_query": 0.6, "max_iterations": 850}` |
| T2I | 10000 | GGNN | 0.99 | not reached | — | — |
