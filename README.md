# llava-onevision-qwen2-0.5b-ov-hf-lora-kobudo

LoRA fine-tuning of [llava-hf/llava-onevision-qwen2-0.5b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf) for recognizing and describing Okinawan martial arts equipment (kobudo weapons and karate gear).

[Read about LLaVA-OneVision - Easy Visual Task Transfer at their blog](https://llava-vl.github.io/blog/2024-08-05-llava-onevision/)

## What it does

The script fine-tunes the LLaVA-OneVision vision-language model using Low-Rank Adaptation (LoRA) so that it can identify and describe kobudo weapons (tonfa, sai, bo, nunchaku, kama, etc.) and karate equipment (makiwara, gi, heavy bag, etc.) from images. Responses are English-only.

Two scripts are available:

- **train** — Fine-tunes the model on a local folder of images and saves the LoRA adapter.
- **inference** — Available as a separate script (`infer_kobudo.py`). Loads the saved adapter and lets you query it interactively with image paths.

### Training details

- Base model: `llava-hf/llava-onevision-qwen2-0.5b-ov-hf`
- Optimized for a single GPU with 12 GB VRAM (e.g. NVIDIA RTX 4070)
- LoRA rank 32, alpha 32, targeting attention and MLP projection layers
- Mixed precision: bfloat16
- Batch size 2 with 8 gradient accumulation steps (effective batch 16)
- Gradient checkpointing enabled to reduce activation memory
- 90 / 10 train / eval split (eval capped at 50 samples)
- Checkpoints and TensorBoard logs written to `./output/kobudo_lora/`

## Requirements

- Python 3.13+
- CUDA-capable GPU (12 GB VRAM recommended)
- [uv](https://github.com/astral-sh/uv)

Install dependencies:

```bash
uv venv
uv sync
```

### Troubleshooting: `llama-cpp-python` build failure on Windows with LLVM/Clang

When building from source with Clang on Windows, the linker (`lld-link`) may fail with undefined OpenMP symbols:

```
lld-link: error: undefined symbol: __kmpc_global_thread_num
lld-link: error: undefined symbol: __kmpc_fork_call
clang++: error: linker command failed with exit code 1
```

This happens even though `libomp.lib` is present in `C:\Program Files\LLVM\lib`, because `lld-link` does not find it automatically. The fix is to disable OpenMP at the CMake level via an environment variable before running `uv sync`:

```powershell
$env:CMAKE_ARGS = "-DGGML_OPENMP=OFF"
uv sync
```

> **Note:** Do not set `$env:LIB` to point at the LLVM lib directory — if `LIB` was previously unset, doing so will strip all Windows SDK paths (e.g. `kernel32.lib`) and break the CMake compiler check entirely. The `-DGGML_OPENMP=OFF` approach is the safe workaround. Performance is not meaningfully affected since llama.cpp uses its own thread pool for parallelism regardless.

### GPU (CUDA) support for `llama-cpp-python` on Windows

Building `llama-cpp-python` from source with CUDA fails on Windows when using LLVM/Clang, because `nvcc` requires MSVC's `link.exe` but the build uses `lld-link.exe` which mishandles manifest generation.

Use the pre-built CUDA 12.4 wheel from the official index instead:

```powershell
uv pip install "llama-cpp-python==0.3.23" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 --force-reinstall
```

This wheel ships `ggml-cuda.dll` but needs `cudart64_12.dll` at runtime. If you only have CUDA 13.x installed, add the CUDA 12.x bin directory (e.g. CUDA 12.9) to your user PATH once:

```powershell
$cudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"
$currentPath = [Environment]::GetEnvironmentVariable("PATH", "User")
[Environment]::SetEnvironmentVariable("PATH", "$cudaPath;$currentPath", "User")
```

After a new terminal session, `llama-cpp-python` will use the GPU automatically.

It is a good idea to pull the model locally:

```sh
hf download llava-hf/llava-onevision-qwen2-0.5b-ov-hf --local-dir "H:\vision-models\llava-onevision-qwen2-0.5b-ov-hf"

hf download llava-hf/llava-onevision-qwen2-7b-ov-hf --local-dir "H:\vision-models\llava-onevision-qwen2-7b-ov-hf"
```

## Training data

Place your images inside a folder. The script looks for images first in `<data-path>/images/`, falling back to `<data-path>/` directly. Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`.

Captions are generated automatically from filenames. If the filename starts with a known weapon or equipment name followed by underscore (e.g. `tonfa_01.jpg`) the model receives a detailed description of that item as its training prompt. Unknown filenames receive a generic prompt.

Default data path: `./training_data`

```
training_data/
└── images/
    ├── tonfa_001.jpg
    ├── sai_weapon.jpg
    ├── bo_staff.png
    └── ...
```

Pre describe the images and add then the correct keywords.

```powershell
uv run python pre_describe_images.py --model "H:\vision-models\llava-onevision-qwen2-7b-ov-hf_Q4_K_M.gguf" --image-dir "C:\Users\Jukka\Dropbox\onevision-lora-kobudo-images\"

uv run python pre_describe_images_minicpm.py --model "H:\vision-models\MiniCPM-V-4_6-Q4_K_M.gguf" --mmproj "H:\vision-models\mmproj-MiniCPM-V-4_6-f16.gguf" --image-dir "C:\Users\Jukka\Dropbox\onevision-lora-kobudo-images\" --overwrite
```

## How to run

### Train

```bash
uv run python train_kobudo_lora.py --data-path ./training_data --output-dir ./output/kobudo_lora
```

```powershell
uv run python train_kobudo_lora.py --base-model "H:\vision-models\llava-hf_llava-onevision-qwen2-0.5b-ov-hf" --data-path "C:\Users\Jukka\Dropbox\onevision-lora-kobudo-images" --output-dir ./output/kobudo_lora_0.5b_2026-05-07
```

Now that the config is in 4-bit, the 7B model should fit in my 12 GB vram...

```powershell
uv run python train_kobudo_lora.py --base-model "H:\vision-models\llava-onevision-qwen2-7b-ov-hf" --data-path "C:\Users\Jukka\Dropbox\onevision-lora-kobudo-images" --output-dir ./output/kobudo_lora
```

All arguments and their defaults:

| Argument           | Default                                     | Description                                                                        |
| ------------------ | ------------------------------------------- | ---------------------------------------------------------------------------------- |
| `--base-model`     | `llava-hf/llava-onevision-qwen2-0.5b-ov-hf` | HuggingFace model ID or local path to the base model                               |
| `--data-path`      | `./training_data`                           | Path to the image folder (checked for an `images/` sub-folder first)               |
| `--output-dir`     | `./output/kobudo_lora`                      | Where to save checkpoints and the final adapter                                    |
| `--rank`           | `32`                                        | LoRA rank — higher values increase capacity but use more VRAM                      |
| `--alpha`          | `32`                                        | LoRA alpha — scaling factor, typically kept equal to `--rank`                      |
| `--epochs`         | `3`                                         | Number of full passes over the training data                                       |
| `--batch-size`     | `2`                                         | Per-device batch size (effective batch = batch-size × gradient-accumulation steps) |
| `--lr`             | `1e-5`                                      | Peak learning rate (cosine schedule with linear warmup)                            |
| `--max-image-size` | `768`                                       | Cap the longest image edge before AnyRes tiling (see note below)                   |
| `--smoke-test`     | `false`                                     | Run a minimal 5-step pass to verify the pipeline without a full training run       |

#### AnyRes tiling and `--max-image-size`

LLaVA-OneVision splits each image into 384 × 384 pixel tiles plus a thumbnail using the AnyRes algorithm. The number of tiles is determined by the nearest supported grid size (pinpoint). Larger images produce more tiles and therefore more vision tokens, which increases VRAM usage:

| `--max-image-size` | Max pinpoint fit | Tiles + thumbnail | ~Vision tokens |
| ------------------ | ---------------- | ----------------- | -------------- |
| `384`              | 384 × 384        | 1 + 1 = 2         | ~590           |
| `768` _(default)_  | 768 × 768        | 4 + 1 = 5         | ~820           |
| `1152`             | 1152 × 1152      | 9 + 1 = 10        | ~1960          |
| `1536`             | 1536 × 1536      | 16 + 1 = 17       | ~3300          |

Values that do not align with a pinpoint (e.g. `1024`) are silently upscaled to the next pinpoint by the processor, so tile counts do not decrease — use `384`, `768`, `1152`, or `1536` only.

### Interactive inference

```bash
uv run python infer_kobudo.py \
  --model-revision <reviewed-commit> \
  --trust-remote-code \
  --lora-dir ./output/kobudo_lora/final
```

```bash
uv run python infer_kobudo.py --lora-dir ./output/kobudo_lora_7b/final --base-model "H:\vision-models\llava-onevision-qwen2-7b-ov-hf"
```

All arguments and their defaults:

| Argument           | Default                                     | Description                    |
| ------------------ | ------------------------------------------- | ------------------------------ |
| `--base-model`     | `llava-hf/llava-onevision-qwen2-0.5b-ov-hf` | Base model ID or local path    |
| `--model-revision` |                                                | Immutable commit hash for a remote model |
| `--trust-remote-code` | `false`                                      | Explicitly allow reviewed model custom code |
| `--lora-dir`       | `./output/kobudo_lora/final`                | Path to the saved LoRA adapter |
| `--max-new-tokens` | `512`                                       | Maximum tokens to generate     |
| `--temperature`    | `0.1`                                       | Sampling temperature           |
| `--top-p`          | `0.9`                                       | Top-p sampling probability     |

You will be prompted to enter an image path. Type `quit` to exit.

## Output

After training the following files are written to `--output-dir`:

- `config.json` — training configuration snapshot
- `training_summary.json` — final statistics (sample counts, epochs, etc.)
- `final/` — the saved LoRA adapter and processor, ready for `PeftModel.from_pretrained`
- `logs/` — TensorBoard event files

## Getting smaller base model

LLaVA-OneVision is a multimodal model — converting it to GGUF requires two
separate files: a backbone GGUF and a vision-projector (mmproj) GGUF.
The Python helper scripts (`llava_surgery_v2.py`,
`convert_image_encoder_to_gguf.py`) are **not bundled** in the Docker image,
so Steps 1 and 3 must be run locally from a cloned llama.cpp repo.

```powershell
# One-time clone
git clone https://github.com/ggml-org/llama.cpp.git C:\Users\Jukka\code\github-other\llama.cpp
pip install torch safetensors
pip install C:\Users\Jukka\code\github-other\llama.cpp\gguf-py

# Pull the CUDA-enabled image (needed for Steps 2 and 4)
docker pull ghcr.io/ggml-org/llama.cpp:full-cuda13

# Step 1 — split out the vision projector and patch the model directory.
# Writes llava.projector + llava.clip alongside the HF weights and removes
# tensors that convert_hf_to_gguf.py cannot handle (image_newline, etc.).
python C:\Users\Jukka\code\github-other\llama.cpp\tools\mtmd\legacy-models\llava_surgery_v2.py `
    -C -m "H:\vision-models\llava-onevision-qwen2-7b-ov-hf"

# Step 1b — llava_surgery_v2.py extracts image_newline into llava.projector but
# does NOT remove it from the safetensors shards or the index. Do that manually:
python -c "
from safetensors import safe_open
from safetensors.torch import save_file
from typing import cast, Any, ContextManager
import glob, json, os

model_path = r'H:\vision-models\llava-onevision-qwen2-7b-ov-hf'

# Remove from shard
for path in [f for f in glob.glob(f'{model_path}/*.safetensors') if 'model' in os.path.basename(f)]:
    tensors = {}
    with cast(ContextManager[Any], safe_open(path, framework='pt', device='cpu')) as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key).clone()
    if 'image_newline' in tensors:
        del tensors['image_newline']
        save_file(tensors, path)
        print(f'Removed image_newline from {os.path.basename(path)}')

# Remove from index
idx_path = f'{model_path}/model.safetensors.index.json'
with open(idx_path) as f:
    idx = json.load(f)
idx['weight_map'].pop('image_newline', None)
with open(idx_path, 'w') as f:
    json.dump(idx, f, indent=2)
print('Index updated.')
"

# Step 2 — convert the patched LLM backbone to FP16 GGUF.
# tools.sh is the default entrypoint; --convert delegates to convert_hf_to_gguf.py.
docker run --gpus all -v "H:\vision-models\:/models" ghcr.io/ggml-org/llama.cpp:full-cuda13 `
    --convert /models/llava-onevision-qwen2-7b-ov-hf `
    --outtype f16 `
    --outfile /models/llava-onevision-qwen2-7b-ov-hf_f16.gguf

# Step 3 — convert the vision projector to its own mmproj GGUF.
# LLaVA-OneVision uses SigLIP which omits several keys the legacy script requires.
# Add them from known SigLIP defaults and from the text_config:
python -c "
import json
path = r'H:\vision-models\llava-onevision-qwen2-7b-ov-hf\config.json'
with open(path) as f: cfg = json.load(f)
cfg['projection_dim'] = cfg['text_config']['hidden_size']  # 3584
cfg['vision_config']['layer_norm_eps'] = 1e-6              # SigLIP default
cfg['vision_config']['hidden_act'] = 'gelu'                # SigLIP activation
with open(path, 'w') as f: json.dump(cfg, f, indent=2)
print('Config patched.')
"

python C:\Users\Jukka\code\github-other\llama.cpp\tools\mtmd\legacy-models\convert_image_encoder_to_gguf.py `
    --llava-projector "H:\vision-models\llava-onevision-qwen2-7b-ov-hf\llava.projector" `
    --output-dir "H:\vision-models" `
    -m "H:\vision-models\llava-onevision-qwen2-7b-ov-hf" `
    --clip-model-is-openclip
# Done. Output file: H:\vision-models\mmproj-model-f16.gguf

# Step 4 — quantize the FP16 backbone to the most useful sizes.
# --quantize delegates to llama-quantize inside the container.
docker run --gpus all -v "H:\vision-models\:/models" ghcr.io/ggml-org/llama.cpp:full-cuda13 `
    --quantize /models/llava-onevision-qwen2-7b-ov-hf_f16.gguf `
    /models/llava-onevision-qwen2-7b-ov-hf_Q4_K_M.gguf Q4_K_M
# llama_model_quantize_impl: model size  = 14527.15 MiB (16.00 BPW)
# llama_model_quantize_impl: quant size  =  4460.75 MiB (4.91 BPW)
# main: quantize time = 153863.51 ms
# main:    total time = 153863.51 ms

docker run --gpus all -v "H:\vision-models\:/models" ghcr.io/ggml-org/llama.cpp:full-cuda13 `
    --quantize /models/llava-onevision-qwen2-7b-ov-hf_f16.gguf `
    /models/llava-onevision-qwen2-7b-ov-hf_Q8_0.gguf Q8_0
# llama_model_quantize_impl: model size  = 14527.15 MiB (16.00 BPW)
# llama_model_quantize_impl: quant size  =  7718.14 MiB (8.50 BPW)
# main: quantize time = 181988.42 ms
# main:    total time = 181988.42 ms

docker run --gpus all -v "H:\vision-models\:/models" ghcr.io/ggml-org/llama.cpp:full-cuda13 `
    --quantize /models/llava-onevision-qwen2-7b-ov-hf_f16.gguf `
    /models/llava-onevision-qwen2-7b-ov-hf_Q2_K.gguf Q2_K
# llama_model_quantize_impl: model size  = 14527.15 MiB (16.00 BPW)
# llama_model_quantize_impl: quant size  =  2870.80 MiB (3.16 BPW)
# main: quantize time = 147674.36 ms
# main:    total time = 147674.36 ms
```

## Convert lora to gguf and test it

```powershell
# Convert the PEFT adapter to a GGUF lora file
# convert_lora_to_gguf.py is bundled in the Docker image
docker run --gpus all `
    -v "H:\vision-models\:/models" `
    -v "C:\Users\Jukka\code\github-paazmaya\mine\llava-onevision-qwen2-0.5b-ov-hf-lora-kobudo\output\kobudo_lora_7b\final:/lora" `
    --entrypoint python3 ghcr.io/ggml-org/llama.cpp:full-cuda13 `
    /app/convert_lora_to_gguf.py `
    --base /models/llava-onevision-qwen2-7b-ov-hf `
    --outfile /models/llava-onevision-qwen2-7b-ov-hf-kobudo-lora.gguf `
    /lora

# Then run inference with --lora
docker run --gpus all -v "H:\vision-models\:/models" --entrypoint /app/llama-mtmd-cli `
    ghcr.io/ggml-org/llama.cpp:full-cuda13 `
    -m /models/llava-onevision-qwen2-7b-ov-hf_Q4_K_M.gguf `
    --mmproj /models/mmproj-llava-onevision-qwen2-7b-ov-hf-f16.gguf `
    --lora /models/llava-onevision-qwen2-7b-ov-hf-kobudo-lora.gguf `
    --image /models/test.jpg `
    -p "What is this Okinawan martial arts item?"
```

### Running inference with llama-mtmd-cli

`llama-mtmd-cli` is the modern multimodal inference tool built into the image.
It requires both the backbone GGUF (`-m`) and the mmproj GGUF (`--mmproj`).

```powershell
# Interactive chat mode (no --image or -p)
docker run --gpus all -v "H:\vision-models\:/models" --entrypoint /app/llama-mtmd-cli `
    ghcr.io/ggml-org/llama.cpp:full-cuda13 `
    -m /models/llava-onevision-qwen2-7b-ov-hf_Q4_K_M.gguf `
    --mmproj /models/mmproj-llava-onevision-qwen2-7b-ov-hf-f16.gguf

# Single image query
docker run --gpus all -v "H:\vision-models\:/models" --entrypoint /app/llama-mtmd-cli `
    ghcr.io/ggml-org/llama.cpp:full-cuda13 `
    -m /models/llava-onevision-qwen2-7b-ov-hf_Q4_K_M.gguf `
    --mmproj /models/mmproj-llava-onevision-qwen2-7b-ov-hf-f16.gguf `
    --image /models/test.jpg `
    -p "What is this Okinawan martial arts item?"
```

Searched for files matching `**/output/kobudo_lora_7b/**`, no matches

Read [](file:///c%3A/Users/Jukka/code/github-paazmaya/mine/llava-onevision-qwen2-0.5b-ov-hf-lora-kobudo/output/kobudo_lora/training_summary.json)

Searched for files matching `**/output/kobudo_lora_7b*`, no matches

Ran terminal command: Get-ChildItem -Recurse "C:\Users\Jukka\code\github-paazmaya\mine\llava-onevision-qwen2-0.5b-ov-hf-lora-kobudo\output\kobudo_lora_7b" | Select-Object FullName, Length

Ran terminal command: Get-Content "C:\Users\Jukka\code\github-paazmaya\mine\llava-onevision-qwen2-0.5b-ov-hf-lora-kobudo\output\kobudo_lora_7b\training_summary.json"

## Training runs done so far

Here's a summary of the completed 7B training run:

**Model**

- Base: `llava-onevision-qwen2-7b-ov-hf`
- LoRA rank: 32, alpha: 32
- Trainable params: 86,491,136 / 4,648,244,768 (**1.86%**)

**Dataset** — 363 images total
| Item | Images | | Item | Images |
|---|---|---|---|---|
| bo | 133 | | tinbe | 21 |
| sai | 72 | | kama | 18 |
| nunchaku | 37 | | tekko | 13 |
| surujin | 12 | | eiku | 11 |
| tonfa | 14 | | manjisai | 8 |
| jo | 14 | | kusarigama | 4 |
| jutte | 2 | | bokken | 2 |
| shuriken | 1 | | kuwa | 1 |

- Train / eval split: **327 / 36**

**Training** (3 epochs, 63 steps)
| Metric | Value |
|---|---|
| Total runtime | ~15h 8min (54,480 s) |
| Final train loss | 18.38 → 17.44 |
| Final eval loss | 17.90 → **16.39** |
| Samples/sec | 0.018 |

**Training Run — 0.5B model, 2026-05-07**

**Model**

- Base: `llava-onevision-qwen2-0.5b-ov-hf`
- LoRA rank 16, alpha 16
- Trainable params: 11,673,600 / 527,595,552 (**2.21%**)

**Dataset** — 636 images, 17 classes
| Item | Images | | Item | Images |
|---|---|---|---|---|
| bo | 199 | | tekko | 49 |
| sai | 112 | | jo | 49 |
| nunchaku | 53 | | kama | 45 |
| tinbe | 27 | | tonfa | 29 |
| bokken | 16 | | surujin | 12 |
| kusarigama | 12 | | eiku | 12 |
| manjisai | 9 | | jutte | 6 |
| shuriken | 3 | | sanbonnunchaku | 2 |
| kuwa | 1 | | | |

- Train / eval split: **586 / 50**

**Training** (2 epochs, 74 steps)
| Metric | Value |
|---|---|
| Total runtime | **23 min 43 s** |
| Samples/sec | 0.823 |
| Train loss | 19.51 → **18.61** |
| Eval loss @ epoch 1.4 | 19.08 |
| Eval loss @ epoch 2 | **18.08** |

**Comparison vs previous 7B run**

|                 | 7B (broken QLoRA) | 0.5B (fixed) |
| --------------- | ----------------- | ------------ |
| Runtime         | ~15h              | **24 min**   |
| Final eval loss | 16.39             | 18.08        |
| Steps/hour      | ~4                | ~187         |

Label masking fixes worked. Here's the comparison:

| Metric                | Before (broken labels) | After (fixed) |
| --------------------- | ---------------------- | ------------- |
| Initial train loss    | 19.51                  | **3.837**     |
| Final train loss      | 18.61                  | **2.718**     |
| Eval loss @ epoch 1.4 | 19.08                  | **2.836**     |
| Eval loss @ epoch 2   | 18.08                  | **2.782**     |
| Runtime               | 23m 43s                | 23m 25s       |

Loss dropped from ~19 to ~2.8 — an 85% reduction. The label masking fix was entirely responsible: the model was previously trying to predict ~700 tokens per sample (image patches + user prompt + answer), averaging the loss over mostly noise. Now it only trains on the ~50–100 answer tokens it should actually learn.

Eval loss (2.782) is very close to train loss (2.718), meaning no overfitting on 2 epochs. The model has headroom to train further — running 3–5 epochs or increasing rank back to 32 could push it lower still.

**Training Run — 0.5B, rank 32, 3 epochs, 2026-05-07c**

| Metric            | Value                                |
| ----------------- | ------------------------------------ |
| Base model        | `llava-onevision-qwen2-0.5b-ov-hf`   |
| LoRA rank / alpha | 32 / 32                              |
| Trainable params  | 23,347,200 / 539,269,152 (**4.33%**) |
| Dataset           | 636 images, 586 train / 50 eval      |
| Total steps       | 111 over 3 epochs                    |
| Runtime           | **37 min 35 s**                      |

**Loss curve**

| Epoch | Train loss | Eval loss |
| ----- | ---------- | --------- |
| 0.03  | 3.837      | —         |
| 1.36  | 2.194      | **2.165** |
| 2.71  | 1.423      | 1.618     |
| 3.00  | 1.376      | **1.614** |

**Comparison across all runs**

| Run                       | Model                | Rank   | Epochs | Final eval loss | Runtime    |
| ------------------------- | -------------------- | ------ | ------ | --------------- | ---------- |
| kobudo_lora_7b            | 7B (broken QLoRA)    | 32     | 3      | 16.39           | ~15h       |
| kobudo*lora_0.5b*…07      | 0.5B (broken labels) | 16     | 2      | 18.08           | 24 min     |
| kobudo*lora_0.5b*…07b     | 0.5B (fixed labels)  | 16     | 2      | 2.782           | 24 min     |
| **kobudo*lora_0.5b*…07c** | **0.5B**             | **32** | **3**  | **1.614**       | **38 min** |

The gap between train loss (1.376) and eval loss (1.614) is healthy — light generalization, no serious overfitting. At this quality level the model should produce correct, specific descriptions. Worth testing with inference now.

## License

Apache-2.0
