---
title: "Built-in models"
description: "The catalog compiled into ignis-server: every model it can fetch, the repository and revision it is pinned at, the cards each loads on, and every file's size and SHA-256."
sidebar:
  order: 3
  badge:
    text: generated
    variant: note
editUrl: false
---

:::note
Generated from the code by `make docs-reference` (`crates/server/src/user_docs.rs`); an edit here is overwritten, and `cargo test` fails while this page and the code disagree.
:::

The models the server knows how to fetch without an operator catalog. Each is pinned file by file, byte count and SHA-256, at a fixed revision of its Hugging Face repository, and nothing outside the binary can change a pin. Each entry states the license its weights are published under, linked to its text ([Get a model](../guides/models.md), [an operator catalog](../guides/operator-catalog.md)).

| Id | Repository | Size | License | Artifact |
|---|---|---|---|---|
| [`qwen3.8-27b`](#qwen38-27b) | [`gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer`](https://huggingface.co/gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer) | 18.1 GiB | [`apache-2.0`](https://www.apache.org/licenses/LICENSE-2.0) | `qwen3_8_27b_nvfp4full-v2.ninfer` |
| [`qwen3.8-27b-abliterated`](#qwen38-27b-abliterated) | [`gpillon/Qwen3.8-27B-nvfp4full-dflash2-abliterated-NInfer`](https://huggingface.co/gpillon/Qwen3.8-27B-nvfp4full-dflash2-abliterated-NInfer) | 18.1 GiB | [`apache-2.0`](https://www.apache.org/licenses/LICENSE-2.0) | `qwen3_8_27b_nvfp4full-v2-huihui-abliterated.ninfer` |
| [`qwen3.8-flash-next`](#qwen38-flash-next) | [`gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis`](https://huggingface.co/gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis) | 68.2 GiB | [`qwen-community-1.0`](https://huggingface.co/gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis/blob/6457921d4e2d4869452b373053b0374381046ba2/LICENSE) | `qwen3_8_flash_next_trellis_a25-v2.ninfer` |
| [`ignis-image-2.1-turbo`](#ignis-image-21-turbo) | [`gpillon/ignis-image-2.1-turbo`](https://huggingface.co/gpillon/ignis-image-2.1-turbo) | 15.6 GiB | [`qwen-research`](https://huggingface.co/gpillon/ignis-image-2.1-turbo/blob/d6912417aa47320cd71c78e19d99872faa5cb63b/LICENSE) | `ignis_image_2_1_turbo-v2.ninfer` |
| [`qwen3.8-27b-16g`](#qwen38-27b-16g) | [`gpillon/Qwen3.8-27B-trellis-3bpw-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-ignis) | 12.5 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-ignis/blob/f5bbd2cc14c9ca573ef5553c100ac69410f1fe58/LICENSE) | `qwen3_8_27b_trellis_sc30-v2.ninfer` |
| [`qwen3.8-27b-abliterated-16g`](#qwen38-27b-abliterated-16g) | [`gpillon/Qwen3.8-27B-trellis-3bpw-abliterated-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-abliterated-ignis) | 12.5 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-abliterated-ignis/blob/94a8bfc0f47ce86403f274be03e2c0f79500727c/LICENSE) | `qwen3_8_27b_trellis_sc30-v2-huihui-abliterated.ninfer` |
| [`swift-1.5-27b`](#swift-15-27b) | [`gpillon/Swift-1.5-Qwen3.8-27B-nvfp4-ignis`](https://huggingface.co/gpillon/Swift-1.5-Qwen3.8-27B-nvfp4-ignis) | 18.1 GiB | [`swift-open-license-1.0`](https://huggingface.co/gpillon/Swift-1.5-Qwen3.8-27B-nvfp4-ignis/blob/890d5744d116caff2ee6746285bf839da175a63e/LICENSE) | `qwen3_8_27b_nvfp4full-v2-ukisai-swift-1.5.ninfer` |
| [`swift-1.5-27b-16g`](#swift-15-27b-16g) | [`gpillon/Swift-1.5-Qwen3.8-27B-trellis-3bpw-ignis`](https://huggingface.co/gpillon/Swift-1.5-Qwen3.8-27B-trellis-3bpw-ignis) | 12.5 GiB | [`swift-open-license-1.0`](https://huggingface.co/gpillon/Swift-1.5-Qwen3.8-27B-trellis-3bpw-ignis/blob/3fe94555a30b3df89a283bf61338281243642166/LICENSE) | `qwen3_8_27b_trellis_sc30-v2-ukisai-swift-1.5.ninfer` |
| [`qwen3.8-27b-12g`](#qwen38-27b-12g) | [`gpillon/Qwen3.8-27B-trellis-2.8bpw-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-2.8bpw-ignis) | 11.9 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-2.8bpw-ignis/blob/15333a0829f055e7ee25d6d5ef84fd8d521518c6/LICENSE) | `qwen3_8_27b_trellis_ig28-v2.ninfer` |
| [`qwen3.8-27b-abliterated-12g`](#qwen38-27b-abliterated-12g) | [`gpillon/Qwen3.8-27B-trellis-2.8bpw-abliterated-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-2.8bpw-abliterated-ignis) | 11.9 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-2.8bpw-abliterated-ignis/blob/e8c856577476cedd7a0b762e8a13512bb4a2c089/LICENSE) | `qwen3_8_27b_trellis_ig28-v2-huihui-abliterated.ninfer` |
| [`qwen4-35b-a3b-trellis-3bpw`](#qwen4-35b-a3b-trellis-3bpw) | [`gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis`](https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis) | 25.7 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis/blob/59fecd8826976b7a88173226a415eccaf77d738f/LICENSE) | `qwen4_35b_a3b.ignis` |
| [`qwen4-35b-a3b-nvfp4`](#qwen4-35b-a3b-nvfp4) | [`gpillon/Qwen4-35B-A3B-NVFP4-ignis`](https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-ignis) | 31.3 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-ignis/blob/ec6749e56b78af1eaa837d87a7e05d4fb2566c8f/LICENSE) | `qwen4_35b_a3b_nvfp4.ignis` |
| [`qwen4-35b-a3b-abliterated-trellis-3bpw`](#qwen4-35b-a3b-abliterated-trellis-3bpw) | [`gpillon/Qwen4-35B-A3B-trellis-3bpw-abliterated-ignis`](https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-abliterated-ignis) | 25.7 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-abliterated-ignis/blob/dc82b60a046a81174329186aacb3ed767bd53683/LICENSE) | `qwen4_35b_a3b_abliterated.ignis` |
| [`qwen4-35b-a3b-abliterated-nvfp4`](#qwen4-35b-a3b-abliterated-nvfp4) | [`gpillon/Qwen4-35B-A3B-NVFP4-abliterated-ignis`](https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-abliterated-ignis) | 31.3 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-abliterated-ignis/blob/85ddd8b247c0246f9bca5812a34c703b8490565c/LICENSE) | `qwen4_35b_a3b_abliterated_nvfp4.ignis` |
| [`qwen3-asr-1.7b`](#qwen3-asr-17b) | [`gpillon/Qwen3-ASR-1.7B-GGUF-ignis`](https://huggingface.co/gpillon/Qwen3-ASR-1.7B-GGUF-ignis) | 1.5 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen3-ASR-1.7B-GGUF-ignis/blob/f8a5263e398c1b3606abedc6b9c74dcbced9f93f/LICENSE) | `Qwen3-ASR-1.7B-Q4_K_M.gguf` |
| [`qwen3-asr-1.7b-q8`](#qwen3-asr-17b-q8) | [`gpillon/Qwen3-ASR-1.7B-GGUF-ignis`](https://huggingface.co/gpillon/Qwen3-ASR-1.7B-GGUF-ignis) | 2.3 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen3-ASR-1.7B-GGUF-ignis/blob/f8a5263e398c1b3606abedc6b9c74dcbced9f93f/LICENSE) | `Qwen3-ASR-1.7B-Q8_0.gguf` |
| [`qwen3-asr-0.6b`](#qwen3-asr-06b) | [`gpillon/Qwen3-ASR-0.6B-GGUF-ignis`](https://huggingface.co/gpillon/Qwen3-ASR-0.6B-GGUF-ignis) | 0.9 GiB | [`apache-2.0`](https://huggingface.co/gpillon/Qwen3-ASR-0.6B-GGUF-ignis/blob/af02916ea7a532a667a907c2a163b16a8c04b433/LICENSE) | `Qwen3-ASR-0.6B-Q8_0.gguf` |
| [`nemotron-3-diarization`](#nemotron-3-diarization) | [`gpillon/Nemotron-3-Diarization-GGUF-ignis`](https://huggingface.co/gpillon/Nemotron-3-Diarization-GGUF-ignis) | 0.2 GiB | [`openmdw-1.1`](https://huggingface.co/gpillon/Nemotron-3-Diarization-GGUF-ignis/blob/d46d59d03be709db18e223b6bf92e8c32d14f422/LICENSE) | `Nemotron-3-Diarization-F16.gguf` |

## Where each model loads

Each built-in model on each card ignis runs on, as the server decides it from the entry's [card class and GPU generation](../guides/models.md#the-catalog), by the rule `model list` and a switch apply: it **loads**; it is **served by** another entry, which answers to its id on that card; or it is **refused**, by its class (`409 model_above_card_class`) or its generation (`409 model_above_gpu_generation`, also when the class refuses it too). A model that loads still has its context and lanes fitted by the [VRAM plan](../concepts/vram-plan.md). The columns are the cards [What it runs on](../start/index.md#what-it-runs-on) names, which also says how far each is verified.

| Model | RTX PRO 6000 | RTX 5090 | RTX 5060 Ti 16 GB, 5070 Ti, 5080 | RTX 5070 | RTX 3090, 3090 Ti | RTX 3060 12 GB, 3080 Ti | RTX 4090 | RTX 4060 Ti 16 GB, 4080 | RTX 4070, 4070 Super, 4070 Ti |
|---|---|---|---|---|---|---|---|---|---|
| *Generation, class* | Blackwell (12.0), 96 GB | Blackwell (12.0), 32 GB | Blackwell (12.0), 16 GB | Blackwell (12.0), 12 GB | Ampere (8.6), 24 GB | Ampere (8.6), 12 GB | Ada (8.9), 24 GB | Ada (8.9), 16 GB | Ada (8.9), 12 GB |
| `qwen3.8-27b` | loads | loads | served by `qwen3.8-27b-16g` | served by `qwen3.8-27b-12g` | served by `qwen3.8-27b-16g` | served by `qwen3.8-27b-12g` | served by `qwen3.8-27b-16g` | served by `qwen3.8-27b-16g` | served by `qwen3.8-27b-12g` |
| `qwen3.8-27b-abliterated` | loads | loads | served by `qwen3.8-27b-abliterated-16g` | served by `qwen3.8-27b-abliterated-12g` | served by `qwen3.8-27b-abliterated-16g` | served by `qwen3.8-27b-abliterated-12g` | served by `qwen3.8-27b-abliterated-16g` | served by `qwen3.8-27b-abliterated-16g` | served by `qwen3.8-27b-abliterated-12g` |
| `qwen3.8-flash-next` | loads | loads | refused (class) | refused (class) | refused (class, generation) | refused (class, generation) | refused (class, generation) | refused (class, generation) | refused (class, generation) |
| `ignis-image-2.1-turbo` | loads | loads | refused (class) | refused (class) | refused (class, generation) | refused (class, generation) | refused (class, generation) | refused (class, generation) | refused (class, generation) |
| `qwen3.8-27b-16g` | loads | loads | loads | refused (class) | loads | refused (class) | loads | loads | refused (class) |
| `qwen3.8-27b-abliterated-16g` | loads | loads | loads | refused (class) | loads | refused (class) | loads | loads | refused (class) |
| `swift-1.5-27b` | loads | loads | served by `swift-1.5-27b-16g` | refused (class) | served by `swift-1.5-27b-16g` | refused (class, generation) | served by `swift-1.5-27b-16g` | served by `swift-1.5-27b-16g` | refused (class, generation) |
| `swift-1.5-27b-16g` | loads | loads | loads | refused (class) | loads | refused (class) | loads | loads | refused (class) |
| `qwen3.8-27b-12g` | loads | loads | loads | loads | loads | loads | loads | loads | loads |
| `qwen3.8-27b-abliterated-12g` | loads | loads | loads | loads | loads | loads | loads | loads | loads |
| `qwen4-35b-a3b-trellis-3bpw` | loads | loads | loads | loads | loads | loads | loads | loads | loads |
| `qwen4-35b-a3b-nvfp4` | loads | loads | refused (class) | refused (class) | refused (class, generation) | refused (class, generation) | refused (class, generation) | refused (class, generation) | refused (class, generation) |
| `qwen4-35b-a3b-abliterated-trellis-3bpw` | loads | loads | loads | loads | loads | loads | loads | loads | loads |
| `qwen4-35b-a3b-abliterated-nvfp4` | loads | loads | refused (class) | refused (class) | refused (class, generation) | refused (class, generation) | refused (class, generation) | refused (class, generation) | refused (class, generation) |

The speech models and the diarizer (`qwen3-asr-1.7b`, `qwen3-asr-1.7b-q8`, `qwen3-asr-0.6b`, `nemotron-3-diarization`) run on the CPU, beside whichever model the card holds, on every card.

## qwen3.8-27b

[`gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer`](https://huggingface.co/gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer) at revision `e961b419b672e183aa55df8c4b975abc82006e8a`, 19,406,949,449 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen3_8_27b_nvfp4full-v2.ninfer.graft.json` | 6,981 | `b87e3c005fb1daf7d6b208da52790f95a3f478732f767f87417a5d7fc23491d1` |
| `qwen3_8_27b_nvfp4full-v2.ninfer` | 19,406,942,468 | `abb1e120d5f1f32d61689604d238227ff579ab76cbd9319628f3b3904fffd9af` |

## qwen3.8-27b-abliterated

[`gpillon/Qwen3.8-27B-nvfp4full-dflash2-abliterated-NInfer`](https://huggingface.co/gpillon/Qwen3.8-27B-nvfp4full-dflash2-abliterated-NInfer) at revision `ef3216949e42c42fc713feffb2e05849d57f0f3b`, 19,406,984,175 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen3_8_27b_nvfp4full-v2-huihui-abliterated.ninfer.graft.json` | 41,707 | `09b0df892c314563192b0a4f102139939d4ef6261fcd210439d4e2636d12e6fe` |
| `qwen3_8_27b_nvfp4full-v2-huihui-abliterated.ninfer` | 19,406,942,468 | `18954280c794cb2ff1fc24ada8158de1df11bf0a0a2ea63f109045af48905ef1` |

## qwen3.8-flash-next

[`gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis`](https://huggingface.co/gpillon/Qwen3.8-Flash-Next-trellis-a25-ignis) at revision `6457921d4e2d4869452b373053b0374381046ba2`, 73,282,482,206 bytes in 6 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen3_8_flash_next_vision-v2.ninfer.conversion.json` | 1,795 | `a1f3f7afd0c58586b11c2e8a15d5e6f85d886570334f11a785c343796173c03c` |
| `qwen3_8_flash_next_mtp_3p0-v2.ninfer.conversion.json` | 179,029 | `a5b2c10fe0745cfe6b8e2914135e44903cfb80acb3f0db21e549e76641f14127` |
| `qwen3_8_flash_next_trellis_a25-v2.ninfer.conversion.json` | 1,183,942 | `9858d9fb03dd66fa2558b5dc6aa6463ee70f00024ffbd746545b231c9514f7a0` |
| `qwen3_8_flash_next_vision-v2.ninfer` | 482,499,840 | `0110bb795ddf70a6f9f3a73efd4a0d2094140e8d4bac2bdf28bf89d229ee1724` |
| `qwen3_8_flash_next_mtp_3p0-v2.ninfer` | 1,037,905,920 | `432fe5c0838027047c5b46c4fde526f3d3ef3d126f00fed1213921f8705988d2` |
| `qwen3_8_flash_next_trellis_a25-v2.ninfer` | 71,760,711,680 | `12e3b265b0678ba935a4b05d1b612ba4b68b3a96c3026d818ad65838985fd864` |

## ignis-image-2.1-turbo

[`gpillon/ignis-image-2.1-turbo`](https://huggingface.co/gpillon/ignis-image-2.1-turbo) at revision `d6912417aa47320cd71c78e19d99872faa5cb63b`, 16,722,262,468 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `ignis_image_2_1_turbo-v2.ninfer.conversion.json` | 617,924 | `a97f04912b9a6d76e828efc02b7e458d0f45d00bc00d794cca39d703ad0f33ca` |
| `ignis_image_2_1_turbo-v2.ninfer` | 16,721,644,544 | `4205dd1932f0801804b0a544fe1340697e4e0a0dea4a276996bcb981006050af` |

## qwen3.8-27b-16g

[`gpillon/Qwen3.8-27B-trellis-3bpw-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-ignis) at revision `f5bbd2cc14c9ca573ef5553c100ac69410f1fe58`, 13,380,186,619 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen3_8_27b_trellis_sc30-v2.ninfer.conversion.json` | 309,495 | `210ab54bfe8b04e5fc4337ee3755c340ea3f21239aa625c505aa2406645a340d` |
| `qwen3_8_27b_trellis_sc30-v2.ninfer` | 13,379,877,124 | `2c4c9ee4d6b25c08da6c2d85840126e73d120564e230f926b6230b5b95ee8b3c` |

## qwen3.8-27b-abliterated-16g

[`gpillon/Qwen3.8-27B-trellis-3bpw-abliterated-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-3bpw-abliterated-ignis) at revision `94a8bfc0f47ce86403f274be03e2c0f79500727c`, 13,380,216,667 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen3_8_27b_trellis_sc30-v2-huihui-abliterated.ninfer.conversion.json` | 339,543 | `b5b61863b218bf722e4786ec8ca5e7ffde03548068f92184f10ecd95f6fd0f61` |
| `qwen3_8_27b_trellis_sc30-v2-huihui-abliterated.ninfer` | 13,379,877,124 | `4929bc8e1fbc747092f96aebae6b81a0b619db452d05a56df3499fbe1afe9ac5` |

## swift-1.5-27b

[`gpillon/Swift-1.5-Qwen3.8-27B-nvfp4-ignis`](https://huggingface.co/gpillon/Swift-1.5-Qwen3.8-27B-nvfp4-ignis) at revision `890d5744d116caff2ee6746285bf839da175a63e`, 19,410,974,902 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen3_8_27b_nvfp4full-v2-ukisai-swift-1.5.ninfer.conversion.json` | 51,122 | `3cf455bb5943d26027a5c7a436405a915992ec7e5819bc029a522ead28c708fb` |
| `qwen3_8_27b_nvfp4full-v2-ukisai-swift-1.5.ninfer` | 19,410,923,780 | `c387c6d019b1e6a42f9e1bb1c2864cee29ea4f501db9de27eedfdfd8248b8912` |

## swift-1.5-27b-16g

[`gpillon/Swift-1.5-Qwen3.8-27B-trellis-3bpw-ignis`](https://huggingface.co/gpillon/Swift-1.5-Qwen3.8-27B-trellis-3bpw-ignis) at revision `3fe94555a30b3df89a283bf61338281243642166`, 13,380,185,268 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen3_8_27b_trellis_sc30-v2-ukisai-swift-1.5.ninfer.conversion.json` | 308,144 | `c3116f23756f7c759d84616cf78486618d424ecc5001bfd823c3ddf08cbb3d2d` |
| `qwen3_8_27b_trellis_sc30-v2-ukisai-swift-1.5.ninfer` | 13,379,877,124 | `3a039cb76d2291e3c68f8df5f7b37ac3e83981eb8090625f8a730a670bab63df` |

## qwen3.8-27b-12g

[`gpillon/Qwen3.8-27B-trellis-2.8bpw-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-2.8bpw-ignis) at revision `15333a0829f055e7ee25d6d5ef84fd8d521518c6`, 12,754,973,515 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen3_8_27b_trellis_ig28-v2.ninfer.conversion.json` | 309,831 | `b19eb010025276cfb59f93db40e41d52db30e104fa89867218ebd6b789ea4ac9` |
| `qwen3_8_27b_trellis_ig28-v2.ninfer` | 12,754,663,684 | `fab06bea49ce114da99ca69588f00b10fb5081c564f9ce60ecbef8b3dbf6d6a5` |

## qwen3.8-27b-abliterated-12g

[`gpillon/Qwen3.8-27B-trellis-2.8bpw-abliterated-ignis`](https://huggingface.co/gpillon/Qwen3.8-27B-trellis-2.8bpw-abliterated-ignis) at revision `e8c856577476cedd7a0b762e8a13512bb4a2c089`, 12,755,003,727 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen3_8_27b_trellis_ig28-v2-huihui-abliterated.ninfer.conversion.json` | 340,043 | `8538a616e669fd99f341e46f56ca33677984bd2b31f414e16f9c3dc0e326078d` |
| `qwen3_8_27b_trellis_ig28-v2-huihui-abliterated.ninfer` | 12,754,663,684 | `8075d0b73c367625b30b90a4d147182fd767ba76784f0080a784b3a0875fb329` |

## qwen4-35b-a3b-trellis-3bpw

[`gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis`](https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-ignis) at revision `59fecd8826976b7a88173226a415eccaf77d738f`, 27,645,565,444 bytes in 1 file.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen4_35b_a3b.ignis` | 27,645,565,444 | `5f9baa0e20bfc2099c9556cfd2969b6655720fb9af45fa0c9529462f481be527` |

## qwen4-35b-a3b-nvfp4

[`gpillon/Qwen4-35B-A3B-NVFP4-ignis`](https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-ignis) at revision `ec6749e56b78af1eaa837d87a7e05d4fb2566c8f`, 33,640,189,339 bytes in 1 file.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen4_35b_a3b_nvfp4.ignis` | 33,640,189,339 | `881541f0d5adc76e68960352f8dca161134829512fc14e3be223e0a21ca9863d` |

## qwen4-35b-a3b-abliterated-trellis-3bpw

[`gpillon/Qwen4-35B-A3B-trellis-3bpw-abliterated-ignis`](https://huggingface.co/gpillon/Qwen4-35B-A3B-trellis-3bpw-abliterated-ignis) at revision `dc82b60a046a81174329186aacb3ed767bd53683`, 27,644,688,971 bytes in 1 file.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen4_35b_a3b_abliterated.ignis` | 27,644,688,971 | `6eaeaac3fd38b57d8b6a560916f612ad8afc310a388c6c8dfe0090e79c8810d2` |

## qwen4-35b-a3b-abliterated-nvfp4

[`gpillon/Qwen4-35B-A3B-NVFP4-abliterated-ignis`](https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-abliterated-ignis) at revision `85ddd8b247c0246f9bca5812a34c703b8490565c`, 33,639,776,918 bytes in 1 file.

| File | Bytes | SHA-256 |
|---|---|---|
| `qwen4_35b_a3b_abliterated_nvfp4.ignis` | 33,639,776,918 | `f2b3574e0bbe93c79beb89b10775522b6c8ae71215533162bf55be21d14387e5` |

## qwen3-asr-1.7b

[`gpillon/Qwen3-ASR-1.7B-GGUF-ignis`](https://huggingface.co/gpillon/Qwen3-ASR-1.7B-GGUF-ignis) at revision `f8a5263e398c1b3606abedc6b9c74dcbced9f93f`, 1,638,144,608 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` | 355,709,472 | `f325a44bdbc23b2df78ed35ad6342da3aabf1e618e1a9ffd1ef8861cb3b1b0f6` |
| `Qwen3-ASR-1.7B-Q4_K_M.gguf` | 1,282,435,136 | `5c5f878af090a70b25dc7a0f1090620e734654e9eceb6f4ac4656423c243974c` |

## qwen3-asr-1.7b-q8

[`gpillon/Qwen3-ASR-1.7B-GGUF-ignis`](https://huggingface.co/gpillon/Qwen3-ASR-1.7B-GGUF-ignis) at revision `f8a5263e398c1b3606abedc6b9c74dcbced9f93f`, 2,520,744,544 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` | 355,709,472 | `f325a44bdbc23b2df78ed35ad6342da3aabf1e618e1a9ffd1ef8861cb3b1b0f6` |
| `Qwen3-ASR-1.7B-Q8_0.gguf` | 2,165,035,072 | `9039c0cbbc13be5c25f2b34fcb70258f68f06b64f67a48831c7e13c72593e1e7` |

## qwen3-asr-0.6b

[`gpillon/Qwen3-ASR-0.6B-GGUF-ignis`](https://huggingface.co/gpillon/Qwen3-ASR-0.6B-GGUF-ignis) at revision `af02916ea7a532a667a907c2a163b16a8c04b433`, 1,019,141,984 bytes in 2 files.

| File | Bytes | SHA-256 |
|---|---|---|
| `mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` | 214,392,608 | `ee5e87436bcf8b1c550edd4300fd0516067d55b547611734d27fbc55ecaec3bc` |
| `Qwen3-ASR-0.6B-Q8_0.gguf` | 804,749,376 | `027ad3329549cd2c14e4ebd7d104e0390566e06570270c33062529474ec56015` |

## nemotron-3-diarization

[`gpillon/Nemotron-3-Diarization-GGUF-ignis`](https://huggingface.co/gpillon/Nemotron-3-Diarization-GGUF-ignis) at revision `d46d59d03be709db18e223b6bf92e8c32d14f422`, 198,805,760 bytes in 1 file.

| File | Bytes | SHA-256 |
|---|---|---|
| `Nemotron-3-Diarization-F16.gguf` | 198,805,760 | `f7a80981d178be5d683aee225166bc03806aac2d9b629f42f418d4e5fd2c8623` |
