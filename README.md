# Q5 — shrink AI models and run them while they stay small

**[العربية](README.ar.md)**

Q5 takes a ready-made AI model and makes its file several times smaller. Its own **reader** then runs the
model straight from the compressed file, without unpacking it first. If you need a normal file for
another program, one command turns it back.

It works with chat models (LLMs), translation, text classification, speech, image networks and
(experimentally) image generators. One command handles all of them.

## Headline result

**Qwen2.5-3B-Instruct on an old laptop** (Intel i7-7820HQ, 16 GB RAM, Quadro M1200 with 4 GB):

| | Original | Q5 |
|---|---|---|
| File size | 6.17 GB | **1.03 GB** (6× smaller) |
| Fits the 4 GB graphics card | ❌ | ✅ |
| Picks the same next word as the original | 100% | 82% Arabic · 81% English |
| Perplexity (lower is better) | 12.43 AR · 9.72 EN | 13.04 AR · 10.96 EN |
| Writing speed on the processor (C engine) | — | **~10 words/s** |

Compressing it took 6.1 hours on that laptop. On this old card (Maxwell, no fast half-precision) the
processor was about 9× faster than the card, so the chat app runs on the processor.

## Quick start

```bash
python الملف_التشغيلي.py
```

An interactive menu opens (in Arabic). Missing libraries are checked and installed automatically
(PyTorch, torchvision, numpy, and transformers when a Hugging Face model is used).

Or use commands directly:

| What you want | Command |
|---|---|
| Compress a ready model (chat, translation, classification, search, images, speech) | `python الملف_التشغيلي.py compress Qwen/Qwen2.5-0.5B-Instruct` |
| Compress an image generator (Stable Diffusion family) | `python الملف_التشغيلي.py compress segmind/tiny-sd` |
| Chat with the last compressed model (or let it draw) | `python الملف_التشغيلي.py chat` |
| Compress a network you wrote (Python file + weights) | `python الملف_التشغيلي.py own --code net.py --weights net.pth --images my_images` |
| Compress a torchvision network (CNN, ViT…) | `python الملف_التشغيلي.py own --make "torchvision.models.resnet18(weights='DEFAULT')" --images my_images` |
| Turn a compressed model back into a normal file | `python الملف_التشغيلي.py unpack models/model_name` |
| See the idea in two minutes | `python الملف_التشغيلي.py demo` |
| Check that everything works | `python الملف_التشغيلي.py test` |

**Level:** add `--level دقيق` (accurate), `--level متوازن` (balanced) or `--level صغير` (small).
For a chat model of a given size: `--gb 2.5`. Without a level, small models get *accurate* and models
from 2 billion numbers up get *balanced*.

**Images (`--images`):** a folder with a few hundred images **of the same kind your model sees**, no labels
needed. This matters most for image networks. Without a folder, a small general set (31 MB) is downloaded.

## More results (measured, not estimated)

**Chat** — Qwen2.5-0.5B-Instruct, 4-core processor, no graphics card:

| | File | Same word as original: Arabic | English | Writing (words/s) |
|---|---|---|---|---|
| Original | 988 MB | 100% | 100% | 16 |
| **Q5 accurate** | **249 MB** | 91% | 92% | 45–62 |
| **Q5 balanced** | **167 MB** | 81% | 81% | 64–82 |
| llama.cpp Q4_K_M | 491 MB | 82% | 88% | 34–44 |
| llama.cpp Q2_K | 415 MB | 70% | 81% | 42 |

(llama.cpp files for this small model are larger than usual; for big models the size gap is smaller.)

**Image networks:**

| Network | Before | After | Accuracy before | After |
|---|---|---|---|---|
| ResNet-18 | 46.8 MB | 4.0 MB | 78.2% | 82.5% |
| MobileNetV3 | 10.2 MB | 1.15 MB | 76.4% | 80.3% |

(The gain in the last two comes from the example images matching the test images, not from compression
making the network smarter.)

**Other kinds:**

| Kind | Before | After | Result |
|---|---|---|---|
| English→Arabic translation (Marian) | 307 MB | 39 MB | 20 of 30 sentences identical |
| Translation (T5) | 242 MB | 31 MB | 23 of 30 sentences identical |
| Sentiment classification | 268 MB | 34 MB | same answer 100% |
| Speech (Whisper-tiny) | 151 MB | 29 MB | error 13.3% before and after (synthetic speech) |
| Drawing (tiny-sd) | 1060 MB | 284 MB | **experimental:** same scene, some details break |

## How it works

1. **Important weights get more precise numbers.** Q5 first asks the original model how much its answer
   changes if each part is slightly wrong, and shares the space out accordingly — even in the word table,
   where common words are kept more precise than rare ones.
2. **Every byte works twice.** One byte describes a group of numbers and at the same time adjusts the next group.
3. **Search before choosing.** Instead of taking the nearest value, it tries 32 paths together and keeps the
   one whose error cancels out.
4. **Each layer fixes the error of the one before.** The original and the compressed model read the same text
   side by side; a layer that receives slightly wrong input is adjusted to still give the right output.
   A fix is only kept if it also works on examples it has not seen.
5. **It learns from the model's own words.** Before compressing, the original model answers everyday questions
   in Arabic and English, and those answers become the examples.
6. **Synthetic speech instead of recordings.** Speech models are compressed using speech generated in code
   (throat, moving mouth, consonants, pauses), so no recordings are needed.
7. **The reader.** A C program built on your machine the first time. It computes straight from the bytes with
   small lookup tables instead of turning every number back into its original.

## What it works with

| Kind | Status |
|---|---|
| Chat LLMs (Qwen, Llama, Mistral, Gemma, Phi, GPT-2…) | ✓ compress + chat. Llama, Mistral, Qwen2 and Qwen3 run on the fast C engine |
| Mixture-of-experts (Mixtral, Qwen-MoE, DeepSeek-V3…) | ✓ (Llama 4: a large part stays uncompressed) |
| Chat with images (Qwen-VL, Gemma 3, LLaVA…) | ✓ the language part is compressed, the vision part is kept |
| Translation and summarizing (T5, Marian, BART…) | ✓ |
| Text classification and search (BERT family) | ✓ |
| Speech (Whisper, wav2vec2…) | ✓ no recordings needed |
| Image generation (Stable Diffusion family) | experimental; video not yet |
| CNNs (ResNet, VGG, MobileNet…), Vision Transformers | ✓ |
| MLP, LSTM, GRU, ConvTranspose | ✓ |

**Speed:** chat models get faster. For the other kinds the gain is **file size**; speed stays about the same.

## Honest limits

- **It is not 100% identical to the original.** The tables above show the difference in numbers.
  For the closest result use `--level 6`.
- **Graphics cards:** supported, but on Windows the fast GPU library (Triton) has no ready build, so a slower
  path is used. On the old Quadro M1200 the processor was faster than the card.
- **`.q5` files only open in Q5.** For any other program, `unpack` gives back a normal (large) file.
- **Long prompts:** llama.cpp reads long text about twice as fast as Q5. Q5 writes faster and its file is smaller.
- **Models bigger than your RAM** are compressed from disk piece by piece. This was tested on a small model
  treated as big, not yet on a truly huge one.
- **Time:** a 0.5B chat model takes about 20 minutes on a 4-core processor; a 3B model took 6 hours.
  Bigger models take longer in proportion.
- **Compression does not make a model smarter.** A small model makes factual mistakes before and after.

## For programmers

```python
import q5

q5.compress(model, data)                 # any PyTorch model; data = a few batches of inputs (no labels)
q5.save(model, "model.q5")
model = q5.load(empty_model, "model.q5") # same model design
weights = q5.unpack("model.q5")          # weights as a normal state_dict

q5.compress_hf("Qwen/Qwen2.5-0.5B-Instruct", bits=4)
q5.chat("models/Qwen2.5-0.5B-Instruct-q5")
model, tok = q5.load_hf("models/Qwen2.5-0.5B-Instruct-q5")
```

```
Q5/
├── الملف_التشغيلي.py     ← start here (menu + commands)
├── examples/            ← compress_qwen2.5_3b.py: the 3B result above
└── q5/
    ├── codec.py          ← the format: how numbers become bytes (encode_torch.py: same on the GPU)
    ├── engine.py         ← compressing one layer: statistics, fixing, rotation, search
    ├── budget.py         ← sharing space by importance
    ├── targets.py        ← which layers get compressed
    ├── pipeline.py       ← any network           ├── lm.py         ← chat models, block by block
    ├── hf.py, anyhf.py   ← Hugging Face models    ├── experts.py    ← mixture-of-experts
    ├── images.py         ← image networks         ├── own.py        ← networks you wrote
    ├── painters.py       ← image generators       ├── artificial.py ← synthetic speech and images
    ├── layers.py, store.py ← compressed layers and the file
    ├── csrc/, native.py  ← reader, search and chat engine in C
    ├── gpu.py, gpu_cupy.py ← graphics-card readers (Triton / CuPy)
    ├── fastchat.py       ← fast chat             ├── tune.py       ← learning by imitation (optional)
    └── textdata.py, rotation.py, tests.py, bench.py, cli.py, bootstrap.py
```

## Requirements

- Python 3.9 or newer, PyTorch 2.1 or newer (installed automatically if missing)
- No C compiler needed: Q5 uses gcc/clang if present, otherwise installs the `ziglang` compiler with pip.
  Without any compiler everything still works through PyTorch, only slower.
- Tested on Windows 11 and Linux

## Ideas we built on

We did not start from zero. These published works shaped Q5:

- A byte that works twice and searching for the best path: [QTIP](https://arxiv.org/abs/2406.11235)
- Each layer fixing the previous one's error: [GPTAQ](https://arxiv.org/abs/2504.02692), [YAQA](https://arxiv.org/abs/2505.22988)
- More space for important weights: [Radio](https://arxiv.org/abs/2505.03031)
- Lookup-table math on the processor: [T-MAC](https://arxiv.org/abs/2407.00088), [Vec-LUT](https://arxiv.org/html/2512.06443v2), [LUT-LLM](https://arxiv.org/html/2511.06174v2)
- Compared against [llama.cpp](https://github.com/ggml-org/llama.cpp) and Qwen's own [GGUF files](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)

**What is new here** is putting them together in one format, plus learning from the model's own answers,
synthetic speech instead of recordings, and one command for every kind of model.
