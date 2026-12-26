# maya-nemochonk-tp

**A 95B mixture-of-experts model at ~93 tok/s on two RTX 3060s and a 2016 Xeon.**

> Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

This is a fork of [Project Maya](https://github.com/mw00/project-maya), taken at v1.2.33
([`dce6cdc8`](https://github.com/mw00/project-maya/commit/dce6cdc8f0edbfd2caaf15b43bb9ac2ab5343f40), 2026-12-20). It
adds three commits to Maya's `maya-nemochonk` engine, for one setup:

- **the model**: NemoChonk-Nano-95B-A7B-Preview, the `Maya-S` IQ2_M GGUF (38.6 GB);
- **the hardware**: two 12 GB RTX 3060s with no P2P link, clock capped at 1500 MHz, a 14-core Xeon E5-2680 v4 and
  31 GB of RAM;
- **the workload**: one agent session at a time, with up to 400,000 tokens of context.

The model does not fit in VRAM, or even in VRAM plus free RAM. Everything outside these commits is Project Maya as
released. Its README is kept as [README.maya.md](README.maya.md).

> This engine is one piece of [overcommit](https://github.com/Andre-Sacilotti/overcommit), which has the scheduler,
> the exact engine config and the scripts that download the model.

## How the model is split

```
GPU 0 + GPU 1   dense layers, mixer, shared expert and vocabulary, in tensor parallel
                + 6,160 routed experts, each one whole on one card
CPU (AVX2)      8,176 routed experts on 14 threads
                 ├─ 5,214 hot ones in an 11 GiB RAM cache, chosen by a profile
                 └─ the rest read through the page cache, from the SSD
```

## Results

Greedy decode, 64 tokens after a 1,024-token prompt, lookup drafting, two runs of each build in ABBA order:

| | previous build of this fork | this build |
|---|---:|---:|
| decode, warm | 88.5–88.9 tok/s | **92.8–93.0 tok/s** |
| 1K prompt, warm | 548–575 tok/s | **678–684 tok/s** |
| first request after loading, decode | 65–71 tok/s | 69–70 tok/s |

The output was token-for-token identical to the reference in every run. This is a short benchmark, and it compares two
builds of this fork, not this fork with upstream. A busy desktop or little free RAM makes it slower.

Returning to a parked conversation of about 4K tokens:

| | time to read the prompt |
|---|---:|
| from scratch | 31–43 s |
| from the SSD | **1.0–1.3 s** |

Answers and log-probabilities matched a conversation that never left the GPU.

## What was changed

**1. Hybrid tensor parallel.** Upstream's tensor parallel stays for the dense parts, while routed experts are placed
whole on a GPU or on the CPU lane. The commit also adds:

- verify kernels for IQ2_S, IQ3_S and IQ3_XXS;
- a mixer all-reduce that overlaps with the expert work;
- a lookup drafter that handles periodic text;
- the expert profile `data/nemochonk-smallT-profile.txt`.

**2. A thread pool fix.** The first commit introduced a race in the CPU thread pool: a late worker could take a chunk
of the next batch and drop it, and the engine then waited forever. This restores upstream's check and adds a stress
test, `nc_test_thread_pool`. If you cherry-pick commit 1, take this one too.

**3. Parked conversations on the SSD.** Upstream's session parking drops what does not fit in its RAM limit. With
`MAYA_NC_SLOT_DISK`, the least recently used conversation goes to a file instead and comes back on its next turn.

| switch | default | meaning |
|---|---:|---|
| `MAYA_NC_TP=1`, `MAYA_NC_TP_HYBRID=1` | off | the hybrid split above |
| `MAYA_NC_HYB_RAM_HOT_MB` | – | size of the RAM cache for hot experts (11000 here) |
| `MAYA_NC_EXPERT_PROFILE` | – | the profile that picks them |
| `MAYA_NC_PERIODIC_DRAFT` | – | periodic lookup drafting (2 here) |
| `MAYA_NC_SLOT_KEEP=1` | off | park idle conversations (upstream) |
| `MAYA_NC_SLOT_MIB` | no limit | RAM limit for them (upstream) |
| `MAYA_NC_SLOT_DISK=DIR` | off | send what does not fit to `DIR` (Linux) |
| `MAYA_NC_SLOT_DISK_MIB` | 16384 | limit on the SSD |

All of Maya's settings are in [docs/SETTINGS.md](docs/SETTINGS.md).

## Build

Linux, CUDA 12.x, CMake, Ninja, two sm_86 GPUs and a CPU with AVX2 and FMA. Two parallel jobs already use several GB
of RAM.

```sh
cmake -S . -B build-tp -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
      -DMAYA_NEMOCHONK_ONLY=ON -DMAYA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86
ninja -C build-tp -j 2 maya-nemochonk
```

## Run

Use [overcommit](https://github.com/Andre-Sacilotti/overcommit) for the pinned downloads and the full JSON config, then:

```sh
python serve/server.py --engine maya --config your-config.json --host 127.0.0.1 --port 18123
```

The server speaks the OpenAI and Anthropic APIs, with tool calls and image input.

## Limitations

- **RAM matters.** About 6.5 GB of cold experts live in the page cache. With only ~4 GiB available, they are read from
  the SSD again and prompts drop to 92–185 tok/s.
- **Not measured:** decode after long prompts, and quality (KL) against another implementation.
- **The production binary was linked incrementally.** The last two commits do not touch GPU code, so it reuses the GPU
  objects from commit 1. A full build of `main` from scratch has not been timed or benchmarked yet.
- Parked conversations are unencrypted, and are lost when the engine stops.
- The commit messages are in Portuguese.

## Branch layout

`main` is the upstream release, the three engine commits, and a last commit that only touches the docs and removes
upstream's CI workflows. See the engine changes with:

```sh
git log f78b279bffd9..main
```

This repo uses SHA-256 object ids, so its commit hashes differ from upstream's. The history is the same, but Git cannot
fetch or merge between it and the SHA-1 upstream.

## Credits and license

The engine, the server and nearly all of the code are by Peasant Smith and the
[Project Maya](https://github.com/mw00/project-maya) contributors.

- `src/nemochonk/` and the paths listed in [LICENSES.md](LICENSES.md) are under the **Project Maya Attribution License
  1.0** ([text](src/nemochonk/LICENSE)). If you redistribute them, the notice at the top of this page has to stay in
  the first section of your README.
- The rest is MIT, see [LICENSE](LICENSE).
- Model files keep their own licenses.
