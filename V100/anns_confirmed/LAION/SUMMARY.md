# Approved ANNS measured operating points

Fastest measured valid point meeting each threshold; actual recalls differ. No numerical interpolation. Values may exceed the plot viewport.

| Dataset | Batch | Method | Target | Actual recall | QPS | Parameters |
|---|---:|---|---:|---:|---:|---|
| LAION | 1000 | Ours | 0.85 | 0.85080 | 58,586 | `{"top_c": 43}` |
| LAION | 1000 | Ours | 0.90 | 0.90040 | 48,506 | `{"top_c": 78}` |
| LAION | 1000 | Ours | 0.95 | 0.95040 | 31,382 | `{"top_c": 178}` |
| LAION | 1000 | Ours | 0.97 | 0.97010 | 19,743 | `{"top_c": 320}` |
| LAION | 1000 | Ours | 0.99 | not reached | — | — |
| LAION | 1000 | cuVS CAGRA | 0.85 | 0.85250 | 301,211 | `{"itopk_size": 256, "max_iterations": 50, "search_width": 1}` |
| LAION | 1000 | cuVS CAGRA | 0.90 | 0.90030 | 200,543 | `{"itopk_size": 128, "max_iterations": 76, "search_width": 1}` |
| LAION | 1000 | cuVS CAGRA | 0.95 | 0.95220 | 92,944 | `{"itopk_size": 256, "max_iterations": 88, "search_width": 2}` |
| LAION | 1000 | cuVS CAGRA | 0.97 | 0.97070 | 59,691 | `{"itopk_size": 256, "max_iterations": 0, "search_width": 4}` |
| LAION | 1000 | cuVS CAGRA | 0.99 | 0.99030 | 17,717 | `{"itopk_size": 1024, "max_iterations": 24, "search_width": 1}` |
| LAION | 1000 | GGNN | 0.85 | 0.85120 | 91,923 | `{"tau_query": 0.6, "max_iterations": 104}` |
| LAION | 1000 | GGNN | 0.90 | 0.90120 | 54,342 | `{"tau_query": 0.6, "max_iterations": 200}` |
| LAION | 1000 | GGNN | 0.95 | 0.95350 | 20,708 | `{"tau_query": 0.6, "max_iterations": 550}` |
| LAION | 1000 | GGNN | 0.97 | 0.97080 | 12,472 | `{"tau_query": 2.0, "max_iterations": 925}` |
| LAION | 1000 | GGNN | 0.99 | 0.99000 | 2,026 | `{"tau_query": 1.5, "max_iterations": 3375}` |
| LAION | 10000 | Ours | 0.85 | 0.85136 | 136,500 | `{"top_c": 46}` |
| LAION | 10000 | Ours | 0.90 | 0.90051 | 83,856 | `{"top_c": 79}` |
| LAION | 10000 | Ours | 0.95 | 0.95048 | 38,283 | `{"top_c": 180}` |
| LAION | 10000 | Ours | 0.97 | 0.97040 | 23,284 | `{"top_c": 312}` |
| LAION | 10000 | Ours | 0.99 | not reached | — | — |
| LAION | 10000 | cuVS CAGRA | 0.85 | 0.85387 | 334,530 | `{"itopk_size": 256, "max_iterations": 52, "search_width": 1}` |
| LAION | 10000 | cuVS CAGRA | 0.90 | 0.90286 | 218,663 | `{"itopk_size": 256, "max_iterations": 80, "search_width": 1}` |
| LAION | 10000 | cuVS CAGRA | 0.95 | 0.95012 | 107,476 | `{"itopk_size": 256, "max_iterations": 80, "search_width": 2}` |
| LAION | 10000 | cuVS CAGRA | 0.97 | 0.97056 | 61,690 | `{"itopk_size": 256, "max_iterations": 72, "search_width": 4}` |
| LAION | 10000 | cuVS CAGRA | 0.99 | 0.99019 | 16,556 | `{"itopk_size": 1024, "max_iterations": 26, "search_width": 1}` |
| LAION | 10000 | GGNN | 0.85 | 0.85707 | 117,703 | `{"tau_query": 0.6, "max_iterations": 112}` |
| LAION | 10000 | GGNN | 0.90 | 0.90171 | 75,819 | `{"tau_query": 0.6, "max_iterations": 200}` |
| LAION | 10000 | GGNN | 0.95 | 0.95312 | 29,221 | `{"tau_query": 0.6, "max_iterations": 512}` |
| LAION | 10000 | GGNN | 0.97 | 0.97066 | 16,950 | `{"tau_query": 0.6, "max_iterations": 887}` |
| LAION | 10000 | GGNN | 0.99 | 0.99021 | 2,505 | `{"tau_query": 1.5, "max_iterations": 3250}` |
