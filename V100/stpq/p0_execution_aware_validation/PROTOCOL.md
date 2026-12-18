# Locked P0 protocol

{
  "created_epoch": 1797584352.0767705,
  "start_commit": "646b19d999b900fd0da6420c53983fc29c31b0d5",
  "uniform": [
    {
      "dims": [
        256,
        256
      ],
      "bits": [
        8,
        8
      ],
      "active_segments": 1,
      "stage1_dim": 256,
      "config_id": "B0"
    },
    {
      "dims": [
        128,
        128,
        256
      ],
      "bits": [
        8,
        8,
        8
      ],
      "active_segments": 2,
      "stage1_dim": 256,
      "config_id": "B1"
    },
    {
      "dims": [
        256,
        256
      ],
      "bits": [
        9,
        7
      ],
      "active_segments": 1,
      "stage1_dim": 256,
      "config_id": "B2"
    },
    {
      "dims": [
        128,
        128,
        256
      ],
      "bits": [
        10,
        8,
        7
      ],
      "active_segments": 2,
      "stage1_dim": 256,
      "config_id": "B3"
    }
  ],
  "widths": {
    "LAION": [
      128,
      160,
      192,
      224,
      256
    ],
    "COHERE": [
      96,
      128,
      160,
      192,
      224,
      256
    ],
    "GIST": [
      64,
      96,
      128,
      160,
      192,
      224,
      256
    ]
  },
  "frozen": {
    "LAION": [
      [
        128,
        128,
        256
      ],
      [
        10,
        8,
        7
      ],
      2
    ],
    "COHERE": [
      [
        192,
        192,
        384
      ],
      [
        16,
        8,
        4
      ],
      1
    ],
    "GIST": [
      [
        160,
        448,
        352
      ],
      [
        16,
        8,
        4
      ],
      1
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
    ]
  },
  "full_fp16": {
    "LAION": 0.96014,
    "COHERE": 0.96717,
    "GIST": 0.914
  },
  "energy_thresholds": [
    0.6,
    0.65,
    0.7,
    0.72,
    0.75,
    0.76,
    0.77,
    0.78,
    0.8,
    0.82,
    0.85,
    0.9
  ],
  "squared_thresholds": [
    0.8,
    0.85,
    0.88,
    0.9,
    0.92,
    0.94,
    0.95,
    0.96,
    0.97,
    0.98,
    0.99
  ],
  "quality_loss_pp": 0.2,
  "bootstrap": {
    "n": 2000,
    "seed": 100,
    "unit": "query",
    "CI": 0.95
  },
  "threshold_diagnostic": {
    "tau": 0.9,
    "near_width": 0.01,
    "decision": "max approximate score among returned Top10; no exact witness repair"
  },
  "reference_hashes": {
    "LAION": {
      "base_sha256": "ccd019574f709405ff970ef1ed0fdfc85353f448140ace8d4c977c74e801f0eb",
      "query_sha256": "60c8c33ed71ee0f97c21c0798f1e1169ccfd515685e653fb50cc8b0088720fd1",
      "gt_sha256": "3d12cf88eceb92ca6ec2b9667feb257b62b4f2b09c5a5813de494bb08081bed5",
      "centers_sha": "cb381ec77c5cc174bd9fbed97aea2d20b7c7dc439abb9f3a955c0b48bd6250e9",
      "labels_sha": "12680583d7bc248f88784ddd44bd44e28bba2f0a5e230aec744327649489e1a5",
      "pairs_file_sha256": "dca6b497167dd862e2c952cdfdff302377c14111e756b8dd53e8ad5bb12cec7e",
      "pair_hashes": {
        "gt": "78939d74c20d2157fcc5618a39fc76353b602005ca67f32058d24331d82f3b7c",
        "random_query": "b47cca5c9007a76457f1ad65615f1fefb2750cc24877ffae8335fb6ff8605604",
        "random_db": "3d2b70c2c2fc590679e3fb67dc1f1a89b88b2d1da1e3ed8a4a2e00db3cd6260b"
      },
      "pair_manifest_sha256": "11a52fd9d783f7388a27b78518d9ce0a71074b45465df4c60ac24a455a61be63",
      "pca_file_sha256": "ac031c3dfffb0fb503ec02fb91e24ef897d83e40fb4911d8f9a3065efa9ba249",
      "pca_sample_sha256": "c9d840d3cd1e04ee27d49df97f2a6a8715adf689f0d960fbfa4aaeeb402e27e1",
      "eval_sample_sha256": "bff88d0192e907dc1f2c3b896a09523bbed18347331da64619a101ee401df045",
      "route_sha256": "2ae443d4ddae1b422d3b821e85343dfd3421b88ceee81c495094b8d74cda9923",
      "budget": [
        32,
        256,
        32
      ],
      "queries": 10000,
      "zero_rows": 0
    },
    "COHERE": {
      "base_sha256": "3d1462f1b16e9f32f869c5b053422dbdd04e3bf6429219f53d4e87c6c71ea1f5",
      "query_sha256": "68c99016c268e2ffaef744d1da60ffc031f65b1d34050d40175836b2bc59991d",
      "gt_sha256": "460d02e67a05ccfc123a369baba27f1a1a035e0248400e334965a4cc22335472",
      "centers_sha": "a90bfa0772846d47eb396bf9e29216e6dba5e64b2fa65f422d9aac8e17855869",
      "labels_sha": "37e91838d2073f5f508779c60bc25b7ac7a797e6e4aae21b7c6c7fb84494a641",
      "pairs_file_sha256": "be039e94d7bac67411e6ceec458cd82ad112098b4c6187069c3954ced4d02335",
      "pair_hashes": {
        "gt": "e399fad2a1397879c101d012dbe2a2323625b5427de9a694c7f94a187b8a16f9",
        "random_query": "b47cca5c9007a76457f1ad65615f1fefb2750cc24877ffae8335fb6ff8605604",
        "random_db": "489becc459acc6cfb3f6949f5034de90d27eb2516e2409560dda9643b84d4264"
      },
      "pair_manifest_sha256": "27707a420b560d0d80fbd4ea0759db3f126c623e4ca4fcbcb6685b727d6f2054",
      "pca_file_sha256": "70cbe129f592225977c1d91925f931c471a9331a918ba96121659a783ebd1d35",
      "pca_sample_sha256": "f54c763028a1bb2e8d21da95b8b0f97a59de5a83467c6d0cb942705ede6c714d",
      "eval_sample_sha256": "983d22fc570e199e79d78c43078ee72111b3050048919be8cf96949d56462e0d",
      "route_sha256": "f4c8ab7e7a49cd1dfd392ed7780e20267b1a8841a667060bda03a125948e7604",
      "budget": [
        96,
        128,
        32
      ],
      "queries": 10000,
      "zero_rows": 0
    },
    "GIST": {
      "base_sha256": "eabb921edee774a3ef5a99bc6c74196b366573e4b8386976b8977629abe77678",
      "query_sha256": "a2898f4447c9bfec2f0d9b20aae8b40dfe16bcda1250ad39c8dbebf547fa2a4f",
      "gt_sha256": "cf41fe60661124e836dc088cb353931d5267f7785bb0401ab8eb7908da624085",
      "centers_sha": "781a93025dd84672e7cb9c3cb05e73f13af71af7204fd7bc3eadd0a708057b05",
      "labels_sha": "713a81092d86aa95b85a7221394972af3ebf87e089aff07010dfcbce9992369b",
      "pairs_file_sha256": "ad60f9cd24a52249a29af5fcf9cba92b0c4e345d9650b470e402d7c008ccfbfd",
      "pair_hashes": {
        "gt": "dbb4ae7360589e1ef187f4b38e1ebde370c828075909719128605a98119f79d2",
        "random_query": "edd74d7c09c55bb3ee87fc1c4cc203d9596fb8a67eb3eb8326aef84688b3483c",
        "random_db": "489becc459acc6cfb3f6949f5034de90d27eb2516e2409560dda9643b84d4264"
      },
      "pair_manifest_sha256": "260ae4d412b45557ed4ac5847a081c7cebf360608e495692eb7c2d776a5da388",
      "pca_file_sha256": "f29c17cdf940624ee1582f5d4cf3c7dc2d16bbcaaa59d1c577b1629c63fb2ee8",
      "pca_sample_sha256": "0e1dddff8a80c4dc200c02aaf56b104732224e1e96c7c670e76defc4744295a0",
      "eval_sample_sha256": "7eec43dc3e5fa4ebf89fe3c8f21d72be51f10f591957e1481ba6b1fe00bbdb23",
      "route_sha256": "2766ecc2629b7b4bdab7920cd23f11fbf9c889d7565d7668c44e615b71869c76",
      "budget": [
        64,
        64,
        16
      ],
      "queries": 1000,
      "zero_rows": 10
    }
  },
  "prior_reference_sources": {
    "LAION": {
      "path": "/home/lwx/V100/stpq/sec3_and_modeb_study/offline/LAION/FP16_REFERENCE.json",
      "sha256": "3a942c8d6ca67592f9eaebf8299ca0894c93aadcd3723217b52a2f6bf26c320f"
    },
    "COHERE": {
      "path": "/home/lwx/V100/stpq/sec3_and_modeb_study/offline/COHERE/FP16_REFERENCE.json",
      "sha256": "df0f811404e1f426121650e8ad184b4b39bfc5c95cb22d21825d1b07f5d4d21e"
    },
    "GIST": {
      "path": "/home/lwx/V100/stpq/sec3_and_modeb_study/offline/GIST/FP16_REFERENCE.json",
      "sha256": "2d41e3063c6f0130eb04c56f238c5d945a35f8e27686ba423b038294b571a08e"
    }
  },
  "P03A": "Unrotated PCA prefix FP16; full original-coordinate FP16 base/query rerank, diagnostic without storage cap.",
  "P03B": "Fixed complete stored representation; prefix of actual rotated columns; recompute FP16 beta_head and delta; keep beta_total.",
  "zero_rule": "Mandatory zero-vector candidates merged at score 0 before global Top-R; route coverage includes mandatory zero set; report raw cluster-only coverage too.",
  "score_proxy": "tr((W.T diag(lambda) W)^2) / sum(lambda^2); W=P.T @ actual_columns, base-only uncentered moment.",
  "LODO": "Minimize training false feasible count, then false infeasible count, then mean excess selected width, then lower threshold; heldout labels never used in threshold selection.",
  "null_predictions": "If no width meets threshold: INFEASIBLE, preserve row.",
  "raw_query_or_gt_read_before_lock": false,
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
      8,
      7
    ],
    [
      10,
      8,
      6
    ],
    [
      12,
      8,
      6
    ],
    [
      12,
      8,
      4
    ],
    [
      16,
      8,
      6
    ],
    [
      9,
      7
    ],
    [
      8,
      4
    ],
    [
      8,
      8
    ],
    [
      8,
      8,
      8
    ]
  ],
  "mapping": "FP16-first and two-tier: first segment; other three-tier: first two segments",
  "integer_lower_bound": "All decreasing integer 16>=b1>b2>b3>=2, mappings h and hm; same S4 constraints; all candidates retained compressed.",
  "performance_timing": false,
  "figures": [
    "PDF",
    "PNG"
  ],
  "confirmed_by": "Explicit user execution request 2026-12-18"
}
