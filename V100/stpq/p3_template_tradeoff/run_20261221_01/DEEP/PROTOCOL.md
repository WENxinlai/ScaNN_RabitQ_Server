# Supplementary DEEP protocol

{
  "dataset": "DEEP",
  "locked_at": 1797862021.2618968,
  "approval": "User separately confirmed supplementary grid; added OpenAI equal-payload equal-width A7333",
  "configs": [
    {
      "bits": [
        16,
        8,
        4
      ],
      "dims": [
        32,
        32,
        32
      ],
      "active_segments": 1,
      "stage1_dim": 32,
      "config_id": "A9333",
      "shape_id": "32b16_32b8_32b4",
      "family": "A",
      "average_bits": 9.333333333333334,
      "degenerate": false,
      "discarded_dim": 0
    },
    {
      "bits": [
        10,
        8,
        7
      ],
      "dims": [
        32,
        32,
        32
      ],
      "active_segments": 2,
      "stage1_dim": 64,
      "config_id": "B8333",
      "shape_id": "32b10_32b8_32b7",
      "family": "B",
      "average_bits": 8.333333333333334,
      "degenerate": false,
      "discarded_dim": 0
    }
  ],
  "grid": [
    {
      "config_id": "A9333",
      "top_c": 32,
      "R": 64,
      "local_k": 128
    },
    {
      "config_id": "A9333",
      "top_c": 32,
      "R": 128,
      "local_k": 128
    },
    {
      "config_id": "A9333",
      "top_c": 64,
      "R": 64,
      "local_k": 128
    },
    {
      "config_id": "A9333",
      "top_c": 64,
      "R": 128,
      "local_k": 128
    },
    {
      "config_id": "A9333",
      "top_c": 96,
      "R": 64,
      "local_k": 128
    },
    {
      "config_id": "A9333",
      "top_c": 96,
      "R": 128,
      "local_k": 128
    },
    {
      "config_id": "A9333",
      "top_c": 128,
      "R": 64,
      "local_k": 128
    },
    {
      "config_id": "A9333",
      "top_c": 128,
      "R": 128,
      "local_k": 128
    },
    {
      "config_id": "B8333",
      "top_c": 32,
      "R": 64,
      "local_k": 128
    },
    {
      "config_id": "B8333",
      "top_c": 32,
      "R": 128,
      "local_k": 128
    },
    {
      "config_id": "B8333",
      "top_c": 64,
      "R": 64,
      "local_k": 128
    },
    {
      "config_id": "B8333",
      "top_c": 64,
      "R": 128,
      "local_k": 128
    },
    {
      "config_id": "B8333",
      "top_c": 96,
      "R": 64,
      "local_k": 128
    },
    {
      "config_id": "B8333",
      "top_c": 96,
      "R": 128,
      "local_k": 128
    },
    {
      "config_id": "B8333",
      "top_c": 128,
      "R": 64,
      "local_k": 128
    },
    {
      "config_id": "B8333",
      "top_c": 128,
      "R": 128,
      "local_k": 128
    },
    {
      "config_id": "cuVS individual",
      "top_c": 32,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 64,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 96,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 128,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 32,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 64,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 96,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 128,
      "R": 0,
      "local_k": null
    }
  ],
  "top_c": [
    32,
    64,
    96,
    128
  ],
  "R": [
    64,
    128
  ],
  "budget": [
    64,
    128,
    128
  ],
  "points": 24,
  "inputs": {
    "base_path": "/home/lwx/.cache/stpq/decoupled_v2/DEEP_base.npy",
    "base_sha256": "772f25c793d8ca2d76ad5e925f86968b5e077cd0f22562606a987a2a80959090",
    "centers_sha256": "9e3e55a173b4327c3477ee30aa16f62dbf4b173afb28ec4b403e38c76a3f4ee8",
    "labels_sha256": "2d5883c2d513b1860f06e65ff71a3d600681038e5f7161661f95b06cd22b469d",
    "pca_path": "/home/lwx/.cache/stpq/p1_method_validation/DEEP/pca.npz",
    "pca_sha256": "5290b1107a31ecd10c5faf6f88255b6e3f45d2e866469e890d2e5b864b86b3a3",
    "query_sha256": "68bf6477f9c8e032bb2ff8f38f3c5b106b012c2ce92134c5805904e3c6df1081",
    "gt_sha256": "cbc97e2a46485d3995bc9e273e3a5a80d48b86a3465cd98f1965c51f7eafdb9c",
    "pairs_gt_sha256": "305a5e160c7d83432387a3d1c807f3994670d590533dbef3fd5603d77c383fb7",
    "read_time": 1797593093.8821135,
    "experiment_lock_sha256": "6e0e8a152763c822f5964c0ef78301d966e2fa900b53a5703ae7fb553b4d8ba7"
  },
  "timing": "Same-dataset exclusive V100; 5 forward/reverse rounds; 2 warmups + 3 sync calls; median/IQR of ten means",
  "representation": "Frozen P2 PCA; 41-rho FP32 LS; FP16 beta_head/delta; mode0; no FP32 base rerank",
  "quality": "Original <=8-bit gate remains; separately report relaxed-payload tradeoff",
  "source": "Historical non-native partition for OpenAI/DEEP; no claim of matching LAION native cuVS partition origin"
}
