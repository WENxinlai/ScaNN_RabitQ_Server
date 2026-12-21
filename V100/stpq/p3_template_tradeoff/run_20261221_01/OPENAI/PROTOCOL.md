# Supplementary OPENAI protocol

{
  "dataset": "OPENAI",
  "locked_at": 1797862021.12666,
  "approval": "User separately confirmed supplementary grid; added OpenAI equal-payload equal-width A7333",
  "configs": [
    {
      "bits": [
        16,
        8,
        4
      ],
      "dims": [
        128,
        384,
        1024
      ],
      "active_segments": 1,
      "stage1_dim": 128,
      "config_id": "A600",
      "shape_id": "128b16_384b8_1024b4",
      "family": "A",
      "average_bits": 6.0,
      "degenerate": false,
      "discarded_dim": 0
    },
    {
      "bits": [
        16,
        8,
        4
      ],
      "dims": [
        192,
        576,
        768
      ],
      "active_segments": 1,
      "stage1_dim": 192,
      "config_id": "A700",
      "shape_id": "192b16_576b8_768b4",
      "family": "A",
      "average_bits": 7.0,
      "degenerate": false,
      "discarded_dim": 0
    },
    {
      "bits": [
        16,
        8,
        4
      ],
      "dims": [
        256,
        512,
        768
      ],
      "active_segments": 1,
      "stage1_dim": 256,
      "config_id": "A7333",
      "shape_id": "256b16_512b8_768b4",
      "family": "A",
      "average_bits": 7.333333333333333,
      "degenerate": false,
      "discarded_dim": 0
    },
    {
      "bits": [
        16,
        8,
        4
      ],
      "dims": [
        256,
        768,
        512
      ],
      "active_segments": 1,
      "stage1_dim": 256,
      "config_id": "A800",
      "shape_id": "256b16_768b8_512b4",
      "family": "A",
      "average_bits": 8.0,
      "degenerate": false,
      "discarded_dim": 0
    },
    {
      "bits": [
        16,
        8,
        4
      ],
      "dims": [
        256,
        960,
        320
      ],
      "active_segments": 1,
      "stage1_dim": 256,
      "config_id": "A850",
      "shape_id": "256b16_960b8_320b4",
      "family": "A",
      "average_bits": 8.5,
      "degenerate": false,
      "discarded_dim": 0
    },
    {
      "bits": [
        16,
        8,
        4
      ],
      "dims": [
        256,
        1152,
        128
      ],
      "active_segments": 1,
      "stage1_dim": 256,
      "config_id": "A900",
      "shape_id": "256b16_1152b8_128b4",
      "family": "A",
      "average_bits": 9.0,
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
        128,
        128,
        1280
      ],
      "active_segments": 2,
      "stage1_dim": 256,
      "config_id": "B7333",
      "shape_id": "128b10_128b8_1280b7",
      "family": "B",
      "average_bits": 7.333333333333333,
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
        224,
        32,
        1280
      ],
      "active_segments": 2,
      "stage1_dim": 256,
      "config_id": "B7458",
      "shape_id": "224b10_32b8_1280b7",
      "family": "B",
      "average_bits": 7.458333333333333,
      "degenerate": false,
      "discarded_dim": 0
    }
  ],
  "grid": [
    {
      "config_id": "A600",
      "top_c": 4,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 4,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 4,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 8,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 8,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 8,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 16,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 16,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 16,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 24,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 24,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 24,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 32,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 32,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 32,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 48,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 48,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 48,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 64,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 64,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 64,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 96,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 96,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 96,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 128,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 128,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 128,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 256,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 256,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 256,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 512,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 512,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 512,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 1024,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 1024,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 1024,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 2000,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 2000,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A600",
      "top_c": 2000,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 4,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 4,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 4,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 8,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 8,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 8,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 16,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 16,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 16,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 24,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 24,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 24,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 32,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 32,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 32,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 48,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 48,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 48,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 64,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 64,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 64,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 96,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 96,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 96,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 128,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 128,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 128,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 256,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 256,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 256,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 512,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 512,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 512,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 1024,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 1024,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 1024,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 2000,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 2000,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A700",
      "top_c": 2000,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 4,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 4,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 4,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 8,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 8,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 8,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 16,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 16,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 16,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 24,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 24,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 24,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 32,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 32,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 32,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 48,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 48,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 48,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 64,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 64,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 64,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 96,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 96,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 96,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 128,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 128,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 128,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 256,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 256,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 256,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 512,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 512,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 512,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 1024,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 1024,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 1024,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 2000,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 2000,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A7333",
      "top_c": 2000,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 4,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 4,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 4,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 8,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 8,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 8,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 16,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 16,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 16,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 24,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 24,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 24,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 32,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 32,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 32,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 48,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 48,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 48,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 64,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 64,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 64,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 96,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 96,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 96,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 128,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 128,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 128,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 256,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 256,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 256,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 512,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 512,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 512,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 1024,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 1024,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 1024,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 2000,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 2000,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A800",
      "top_c": 2000,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 4,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 4,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 4,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 8,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 8,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 8,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 16,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 16,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 16,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 24,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 24,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 24,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 32,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 32,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 32,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 48,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 48,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 48,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 64,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 64,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 64,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 96,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 96,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 96,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 128,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 128,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 128,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 256,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 256,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 256,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 512,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 512,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 512,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 1024,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 1024,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 1024,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 2000,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 2000,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A850",
      "top_c": 2000,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 4,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 4,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 4,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 8,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 8,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 8,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 16,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 16,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 16,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 24,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 24,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 24,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 32,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 32,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 32,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 48,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 48,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 48,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 64,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 64,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 64,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 96,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 96,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 96,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 128,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 128,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 128,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 256,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 256,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 256,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 512,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 512,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 512,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 1024,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 1024,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 1024,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 2000,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 2000,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "A900",
      "top_c": 2000,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 4,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 4,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 4,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 8,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 8,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 8,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 16,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 16,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 16,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 24,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 24,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 24,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 32,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 32,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 32,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 48,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 48,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 48,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 64,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 64,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 64,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 96,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 96,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 96,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 128,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 128,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 128,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 256,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 256,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 256,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 512,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 512,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 512,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 1024,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 1024,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 1024,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 2000,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 2000,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7333",
      "top_c": 2000,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 4,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 4,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 4,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 8,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 8,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 8,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 16,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 16,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 16,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 24,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 24,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 24,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 32,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 32,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 32,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 48,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 48,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 48,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 64,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 64,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 64,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 96,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 96,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 96,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 128,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 128,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 128,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 256,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 256,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 256,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 512,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 512,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 512,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 1024,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 1024,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 1024,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 2000,
      "R": 32,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 2000,
      "R": 64,
      "local_k": 32
    },
    {
      "config_id": "B7458",
      "top_c": 2000,
      "R": 128,
      "local_k": 32
    },
    {
      "config_id": "cuVS individual",
      "top_c": 4,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 8,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 16,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 24,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 32,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 48,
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
      "config_id": "cuVS individual",
      "top_c": 256,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 512,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 1024,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "cuVS individual",
      "top_c": 2000,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 4,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 8,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 16,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 24,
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
      "top_c": 48,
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
    },
    {
      "config_id": "Full FP16",
      "top_c": 256,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 512,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 1024,
      "R": 0,
      "local_k": null
    },
    {
      "config_id": "Full FP16",
      "top_c": 2000,
      "R": 0,
      "local_k": null
    }
  ],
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
  "R": [
    32,
    64,
    128
  ],
  "budget": [
    64,
    64,
    32
  ],
  "points": 338,
  "inputs": {
    "base_path": "/home/lwx/.cache/e2e_final/stage1/OPENAI/base.npy",
    "base_sha256": "c8b5918ff3cd7249d55cd45c36c97d9b48c85fb5d2ad451a9e769f06b0ab609a",
    "centers_sha256": "d371d862314511fd8bd1be9c08f09b2ad2dca2934030ec4b6948ed66c30a3af5",
    "labels_sha256": "9a56d11f11cba10f04d49ae3c85118d88e8cafdff3114510b4407cac743b6b0b",
    "pca_path": "/home/lwx/.cache/e2e_final/stage1/OPENAI/pca.npz",
    "pca_sha256": "6dcf56db6fdc5ff757fbcd8b347edd847f0e479e03a1e5b9bf57a5cd9437c979",
    "query_sha256": "cd77ecfbe3797d8e5b178758307b3462086ca7828cd3beede78acb00b10f7d19",
    "gt_sha256": "c3c6bdf17c6d0e2c0eaa4c9a70b54660622c75b709a251714358f950b9e27266",
    "pairs_gt_sha256": "c54caaa2e047623ad782a35762fd1226790d9ef1468f247845008ecf2d268a57",
    "read_time": 1797593407.320208,
    "experiment_lock_sha256": "6e0e8a152763c822f5964c0ef78301d966e2fa900b53a5703ae7fb553b4d8ba7"
  },
  "timing": "Same-dataset exclusive V100; 5 forward/reverse rounds; 2 warmups + 3 sync calls; median/IQR of ten means",
  "representation": "Frozen P2 PCA; 41-rho FP32 LS; FP16 beta_head/delta; mode0; no FP32 base rerank",
  "quality": "Original <=8-bit gate remains; separately report relaxed-payload tradeoff",
  "source": "Historical non-native partition for OpenAI/DEEP; no claim of matching LAION native cuVS partition origin"
}
