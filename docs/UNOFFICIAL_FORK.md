# About this unofficial fork

This is a personal, **unofficial** fork of [Strata](https://github.com/Niko1221/Strata). It is not made, reviewed,
endorsed or supported by Niko1221 or the Strata contributors.

It is also **heavily vibe-coded**: most of the changes were written with an AI coding assistant and tuned by
measurement on one PC. Treat it as an experiment. There is no promise that it works, stays correct or gets updates.

**Problems with this fork:** do not report them to the Strata project. If you want something that is supported, use
[the official Strata](https://github.com/Niko1221/Strata).

## The one PC it was made for

| Part | Used here |
| --- | --- |
| Main card | NVIDIA RTX 3060 12 GB |
| Second card | NVIDIA RTX A2000 6 GB, no peer-to-peer link between the cards |
| CPU and RAM | Xeon W-2223 (4 cores, AVX-512), 30 GB |
| System | Ubuntu 26.04, CUDA 13 |
| Model | Qwen4-35B-A3B-Unbound, Strata Compact pack |
| Base | Strata v0.2.30 (engine 0.1.79) |

Nothing else has been tested with these changes: no other cards, no other models, no AMD, Intel, Mac or Windows. Kernel
sizes and default settings were picked for these two cards and may be slower, or fail, on yours.

## What is different from Strata

- **Two-card expert parallelism** (`--ep-device N`): both cards compute experts in the same step and exchange results
  through system memory. It needs a `.strata` pack, `--expert-profile` and the expert cache. This is separate from the
  layer split in [MULTI_GPU.md](MULTI_GPU.md).
- **Int8 expert kernels**, on by default. They round differently from Strata's own kernels (about 1% relative RMS on the
  expert stage), so **output can differ from official Strata**. `STRATA_Q4S_Q8=0` turns them off.
- **Faster expert kernel for reading prompts**, on by default and also slightly approximate. `STRATA_Q4S_TC2=0` turns it off.
- **Output head split** across the two cards when `--ep-device` is used.
- **LoRA adapters** (`--lora NAME=PATH`, repeatable): one adapter per request. It does not combine with `--batch`,
  `--loop-adapter` or a layer split.

### Settings

| Environment variable | What it does |
| --- | --- |
| `STRATA_EP_SHARE` | Share of the hottest experts handed to the second card. Default 0.40; 0.45 is used here. |
| `STRATA_EP_RANKS` | Hand-offs come only from this many top-ranked experts per layer. Default 160. |
| `STRATA_EP_RESERVE_MIB` | Memory left free on the second card, in MiB. Default 1700; 400 is used here. |
| `STRATA_EP_HEAD_SHARE` | Share of the output head computed on the second card. Default 0.40. |
| `STRATA_Q4S_V6=0` | Go back to the older int8 expert kernel. |
| `STRATA_DF2_HEAD_Q4=1` | Store the DFlash2 draft head as Q4_0. Affects drafts only. |
| `STRATA_Q80_B6=1` | Use the other Q8_0 matrix layout on NVIDIA. |
| `STRATA_QSA_TILE=1` | Experimental prompt attention. No end-to-end gain was measured. |

## Measured on that PC

| | Official 0.1.79, RTX 3060 only | This fork, both cards |
| --- | --- | --- |
| Generation, 6 prompts | 74.2 tok/s | 121.7 tok/s (+64%) |
| Generation with a 20.7K-token context | about 67 tok/s | 115.9 tok/s (+73%) |
| Reading a 20.7K-token prompt | about 1,800 tok/s | about 2,290 tok/s (+27%) |
| 8-turn agent test | 59.2 s | about 42 s (-29%) |
| 217K-token context, reading / generation | 1,517 / 28.4 tok/s | 1,845 / 32.8 tok/s (earlier build, no picture reader) |
| Accuracy check, same questions and scoring | 41/42 | 41/42 (earlier build) |

The current build scores 42/42, but only after one check was relaxed, so do not read that as better than official Strata.

These are the author's own runs on one machine, not independent benchmarks. Part of the gain is the second card and part
is the kernels and tuned settings. Generation speed also moves by a few tok/s with the text. 42 questions are far too few
to prove that accuracy is unchanged.

## Installing

**The installers, `strata launch` downloads and update scripts in this repository's docs come from the official project.
They give you official Strata, without the changes above.** To get this fork you must build the engine from source.

This is the configuration used on the PC above (Linux, CUDA 13, gcc 13, CMake 3.31+, Ninja), run from the repository root:

```sh
cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCUDAToolkit_ROOT="$CUDA_HOME"
cmake --build build --target strata
```

`CMAKE_CUDA_ARCHITECTURES=86` builds for RTX 30 series cards only. The launcher does not know `--ep-device` or `--lora`;
pass them to the engine yourself.

## Credit and license

Strata is the work of [Niko1221 and the Strata contributors](https://github.com/Niko1221/Strata). The sponsor links in the
README go to them, not to this fork. The [MIT license](../LICENSE) is unchanged.
