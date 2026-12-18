# P1 locked protocol

Approved workload, grid and selection rules; no post-test retuning.

```json
{
  "locked_epoch": 1797592203.516141,
  "start_commit": "8916d78cd7dc2f6476dd5e97c59b26d41f36fc18",
  "confirmed": "User explicitly approved four protocol questions, with Top3, seeds and oracle additions",
  "formal_configs": {
    "LAION": [
      [
        "B2",
        [
          9,
          7
        ],
        [
          256,
          256
        ]
      ],
      [
        "B3",
        [
          10,
          8,
          7
        ],
        [
          128,
          128,
          256
        ]
      ],
      [
        "B4",
        [
          9,
          9,
          7
        ],
        [
          128,
          128,
          256
        ]
      ]
    ],
    "COHERE": [
      [
        "A1",
        [
          16,
          8,
          4
        ],
        [
          192,
          192,
          384
        ]
      ],
      [
        "A2",
        [
          16,
          8,
          4
        ],
        [
          160,
          288,
          320
        ]
      ],
      [
        "B1",
        [
          10,
          8,
          7
        ],
        [
          224,
          32,
          512
        ]
      ]
    ],
    "GIST": [
      [
        "A1",
        [
          16,
          8,
          4
        ],
        [
          160,
          448,
          352
        ]
      ],
      [
        "A2",
        [
          16,
          8,
          4
        ],
        [
          128,
          576,
          256
        ]
      ],
      [
        "B1",
        [
          10,
          8,
          7
        ],
        [
          224,
          32,
          704
        ]
      ]
    ]
  },
  "budgets": {
    "LAION": [
      32,
      256,
      32
    ],
    "COHERE": [
      96,
      128,
      32
    ],
    "GIST": [
      64,
      64,
      16
    ],
    "OPENAI": [
      64,
      64,
      32
    ],
    "DEEP": [
      64,
      128,
      128
    ]
  },
  "full_fp16_reference": {
    "LAION": 0.96014,
    "COHERE": 0.96717,
    "GIST": 0.914
  },
  "top_c": [
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    256,
    512,
    1024,
    2000
  ],
  "R_grid": {
    "COHERE": [
      32,
      64,
      128
    ],
    "GIST": [
      16,
      32,
      64,
      128
    ]
  },
  "timing": {
    "boundary": "GPU FP32 query to GPU original Top10 IDs; excludes build/JIT/transfers",
    "rounds": 5,
    "directions": 2,
    "warmup_per_slot": 2,
    "calls_per_slot": 3,
    "aggregate": "median/IQR of 10 group means",
    "speed_CI": "paired bootstrap 2000 resamples of paired round-direction groups; seed100",
    "phase": "separate CUDA-event calls, 10 samples; no event instrumentation in formal wallclock",
    "exclusive": true
  },
  "allocator": {
    "templates": [
      [
        16,
        8,
        4
      ],
      [
        10,
        8,
        7
      ],
      [
        9,
        7
      ]
    ],
    "alignment": 32,
    "max_stage1": 256,
    "max_payload_bits": 8,
    "spectral_thresholds": [
      0.65,
      0.7,
      0.76,
      0.77,
      0.8
    ],
    "neighbor_widths": [
      -32,
      0,
      32
    ],
    "top_splits_per_width": [
      1,
      3
    ],
    "pseudo_sizes": [
      128,
      512,
      2048
    ],
    "main_seed": 100,
    "stability_seeds": [
      42,
      100,
      2026
    ],
    "stability_size": 512,
    "pseudo_rule": "Nonzero base rows, fixed RNG; exact Top100 excludes self before ranking; no query/GT reads during selection",
    "quality": "FP16 recall loss <=.002; coverage >= FP16 recall-.002 necessary; neighbor IP RMSE <= native individual on identical pseudo pairs; memory/payload caps",
    "choice": "Minimum independently measured pseudo-query GPU latency among calibration-passing candidates; no fallback presented as pass",
    "LODO": "Use only base-calibration data from other datasets to choose size: maximize viable selections then minimize disagreements with their 2048-sample decision then minimize size. Heldout own base calibration is allowed; no formal test quality used.",
    "A0": "Minimum theoretical distortion subject to memory/payload/kernel shape, no energy floor",
    "A1": "A0 + E1>=.70",
    "A2": [
      "A0 + E1>=.76",
      "A0 + E1>=.77"
    ],
    "oracle": "After selection lock: union of generated top3 candidates, spectral allocator selections, explicit historical/S4/S5 configs for primary datasets; no test-informed new candidates"
  },
  "attribution": {
    "dataset": "LAION",
    "dims": [
      128,
      128,
      256
    ],
    "bits": [
      [
        8,
        8,
        8
      ],
      [
        10,
        8,
        7
      ]
    ],
    "rotation": [
      false,
      true
    ],
    "beta_head": [
      false,
      true
    ],
    "beta_delta": [
      false,
      true
    ],
    "final_formula": "Full frozen offline representation IP + enabled beta_head + enabled beta_delta. delta=FP16(beta_total-beta_head), unchanged by toggle; main query candidate IDs plus fixed C3 candidate replay.",
    "fixed_candidates": "C3=[10,8,7], rotation on, both biases on",
    "pairs": "same frozen 100K random and all GT Top100 pairs",
    "bootstrap": 2000
  },
  "input_policy": "Primary datasets frozen native cuVS K2000, PCA and pairs; OPENAI/DEEP reuse historical partitions, supplement missing PCA/reference only in new cache. LAION_TEXT spectra only.",
  "extra_budgets_note": "OPENAI historical tc64/R64/lk32; DEEP historical tc64/R128/lk128, both10K. Partition types explicitly distinct; new L2-routed FP16 references measured after lock.",
  "correction": "Evaluate mode0 delta and mode2 direct-total plus FP32 head correction for numerical audit; select mode2 only if mode0 differs from offline reference >.02pp, without changing budgets. Frozen A1/B3 retain archived production mode.",
  "unpack_cost": "Standalone decode kernel and same-routing predecoded-head Stage1 counterfactual, explicitly not an additive pure decode time or an official index storage result",
  "test_query_selection": false,
  "figures": [
    "PNG",
    "PDF"
  ]
}
```
