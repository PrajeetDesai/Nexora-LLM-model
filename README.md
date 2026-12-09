# GPT from Scratch: a 124M-parameter language model in PyTorch

A GPT-2-style language model written from the ground up in PyTorch, with everything around it:
downloading Wikipedia, GPT-2 tokenization, a training loop, text generation, and a desktop app
for trying the model and seeing how it chooses each word.

![The GPT Playground desktop app](docs/playground.png)

*The desktop app, with OpenAI's GPT-2 weights loaded into this project's model. Each colored block is one
token. The table on the right lists the tokens the model considered for the selected word ("altitude").*

## What's inside

- **Model** ([scripts/model.py](scripts/model.py)): a decoder-only transformer with GPT-2 small's layout:
  12 layers, 12 attention heads, hidden size 768, a 1,024-token context and 124M parameters. It has
  pre-LayerNorm blocks, causal self-attention, a GELU feed-forward layer, weight tying between the input
  embedding and the output layer, and a key/value cache for fast generation.
- **Data** ([download_data.py](scripts/download_data.py), [prepare_data.py](scripts/prepare_data.py),
  [data_loader.py](scripts/data_loader.py)): 156,289 English Wikipedia articles (about 163M tokens),
  tokenized with GPT-2's byte-level BPE tokenizer and split 80/20 by article into training and validation sets.
- **Training** ([train.py](scripts/train.py)): AdamW, learning-rate warm-up then cosine decay, gradient
  accumulation and clipping, mixed precision and gradient checkpointing on NVIDIA GPUs, early stopping on
  validation loss, resumable checkpoints and a loss-curve plot.
- **Generation** ([generate.py](scripts/generate.py)): temperature, top-k, top-p (nucleus sampling) and a
  repetition penalty, with tokens printed as they are produced.
- **Desktop app** ([gui.py](scripts/gui.py)): type a prompt and watch the text appear. Settings can change
  during a generation, and clicking any generated word shows the model's top candidates for it.
- **GPT-2 import** ([import_gpt2.py](scripts/import_gpt2.py)): loads OpenAI's released GPT-2 small weights
  into this project's model, which checks that the model code is correct (see [Results](#results)).

## Results

| Model | Parameters | Context | Validation loss* |
|---|---|---|---|
| `demo-tiny-cpu`: trained in this project on a CPU (704 steps, 1.4M tokens) | 7.2M | 128 tokens | 6.70 |
| `gpt2-openai`: OpenAI's GPT-2 weights loaded into this project's model | 124.4M | 1,024 tokens | **3.37** |

\* Cross-entropy on this project's Wikipedia validation set; lower is better.

The full 124M model was not trained in this project: that needs an NVIDIA GPU, and the development machine
had none. Instead, OpenAI's trained GPT-2 weights were loaded into this project's own model code. Its
output matches Hugging Face's reference GPT-2 to within 0.0001 and picks the same next token at every
position, which shows the model code is correct. Generating with the key/value cache gives the same result
as recomputing the whole text.

The small CPU-trained model learns the basics of English but does not yet write sensible text. Its training curve:

![Loss curve of the demo model](models/demo-tiny-cpu/loss_curve.png)

## Requirements

- **Windows 10 or 11** for the one-step setup script and the app launcher. The Python code also runs on
  Linux and macOS; see [Linux and macOS](#linux-and-macos).
- **Python 3.12 or newer**, from [python.org](https://www.python.org/downloads/). Its installer includes
  Tkinter, which the desktop app needs.
- **Several GB of free disk space**: PyTorch takes about 1 GB (CPU build) to about 4 GB (GPU build), and the
  GPT-2 weights about 1 GB (the download plus the converted copy). The training data needs about 1 GB more.
- **An NVIDIA GPU is optional.** The app runs on a CPU. A GPU is needed only to train the full model.

## Quick start: run the app (Windows)

Model files are not stored in this repository, because GitHub refuses files over 100 MB. Step 3 creates one.

**1. Get the code**

```powershell
git clone https://github.com/prajeet-desai-ssm/Spray_dyer_AI.git
cd Spray_dyer_AI
```

**2. Set up the Python environment** (once)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
```

This creates a `.venv` folder and installs PyTorch and the other packages. It installs PyTorch's CUDA build
if it finds an NVIDIA GPU, and its CPU build otherwise. Add `-Torch cpu` to force the CPU build. At the end,
it checks that every package imports and reports whether PyTorch can see a GPU.

**3. Get a trained model** (once)

```powershell
.venv\Scripts\python.exe scripts\import_gpt2.py
```

This downloads GPT-2 small (548 MB) from Hugging Face and saves it as `models\gpt2-openai\best.pt`. If the
Wikipedia data has been prepared (see [Train your own model](#train-your-own-model)), it also measures the
model's validation loss.

**4. Start the app**

```powershell
.\LLM_Playground.bat
```

You can also double-click `LLM_Playground.bat` in File Explorer, or run
`.venv\Scripts\python.exe scripts\gui.py`. The app loads the newest model in the `models` folder by itself.
To open a different one, pick it from the Model list at the top and click **Load**, or use **Browse…**.

## Using the app

1. **Type the start of a sentence** in the Prompt box, and the model continues it. This is a
   text-completion model, not a chatbot: `The river flows through` works much better than `What is a river?`.
2. **Click Generate** or press **Ctrl+Enter**. **Esc** stops. **Continue** adds more text to the output.
3. **Click any generated word** to see the tokens the model considered at that point, with their
   probabilities before and after the settings.

| Setting | What it does | Suggested |
|---|---|---|
| Temperature | Lower gives safer, more predictable text; higher gives more variety. 0 always picks the likeliest token. | 0.7 |
| Top-k | Samples only from the k likeliest tokens. | 50 |
| Top-p | Samples only from the fewest likeliest tokens whose probabilities add up to p. | 0.9 |
| Repetition penalty | Makes tokens already in the text less likely, which stops loops. | 1.2 |
| Max new tokens | How many tokens to generate. | 100–200 |
| Seed | The same seed and settings give the same text. Leave it empty for a random one. | empty |
| Stop at end of text | Stops when the model emits its end-of-document token. | on |

**What to expect:** GPT-2 writes fluent, grammatical English, but facts are often wrong. In the screenshot
above, James Clerk Maxwell did not discover gravitational waves. A 124M-parameter model learns how text
reads, not reliable facts. On a 4-core CPU it writes about 8 tokens per second.

## Generate from the command line

```powershell
# One prompt
.venv\Scripts\python.exe scripts\generate.py --prompt "The river flows through" --temperature 0.7 --top-p 0.9 --repetition-penalty 1.2 --seed 42

# Type prompts one after another
.venv\Scripts\python.exe scripts\generate.py
```

Other options are `--checkpoint`, `--top-k`, `--max-new-tokens` and `--keep-going`, which carries on past
the end-of-document token. Run `.venv\Scripts\python.exe scripts\generate.py --help` for the full list.

## Train your own model

**1. Download Wikipedia articles** (420 MB, 156,289 articles). Add `--shards N` for more of the 41 files.

```powershell
.venv\Scripts\python.exe scripts\download_data.py
```

**2. Tokenize the articles and split them 80/20** into `data\train.bin`, `data\val.bin` and `data\meta.json`:

```powershell
.venv\Scripts\python.exe scripts\prepare_data.py
```

**3. Optional checks:** print a sample batch, and print the model's layer summary with a few test training steps.

```powershell
.venv\Scripts\python.exe scripts\data_loader.py
.venv\Scripts\python.exe scripts\model_summary.py
```

**4. Train.** On an NVIDIA GPU, this trains the full 124M model for 3 epochs:

```powershell
.venv\Scripts\python.exe scripts\train.py              # results go to models\gpt124m\
.venv\Scripts\python.exe scripts\train.py --resume     # continue after an interruption (Ctrl+C saves first)
```

If the GPU runs out of memory, lower `--batch-size` and raise `--grad-accum` by the same factor. Without a
GPU, this command trains the small demo model in under an hour on a 4-core CPU:

```powershell
.venv\Scripts\python.exe scripts\train.py --run-name demo-tiny-cpu --n-layer 4 --n-head 4 --n-embd 128 --seq-len 128 --batch-size 16 --grad-accum 1 --lr 2e-3 --warmup-steps 30 --epochs 0.011 --eval-interval 100 --eval-batches 16 --ckpt-interval 200 --no-grad-checkpointing
```

Each run writes `best.pt` (the weights with the lowest validation loss), `last.pt` (the full training state
for `--resume`), `history.json` and `loss_curve.png` to `models\<run-name>\`. The app lists the new model
in its Model list.

## Linux and macOS

The setup script and launcher are for Windows, but the Python code runs elsewhere too. It was developed
and tested on Windows only.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch                 # pytorch.org lists the right command for an NVIDIA GPU
pip install -r requirements.txt
python scripts/import_gpt2.py
python scripts/gui.py
```

On Ubuntu and Debian, the app also needs Tkinter: `sudo apt install python3-tk`.

## Project structure

```
├── LLM_Playground.bat      Starts the desktop app (Windows)
├── setup_env.ps1           Creates .venv and installs PyTorch and the requirements (Windows)
├── requirements.txt        Python packages, apart from PyTorch
├── pyrightconfig.json      Strict type-checking settings for VS Code / Pyright
├── docs/                   README images
├── models/                 Checkpoints (created locally; not stored in Git)
└── scripts/
    ├── model.py            The GPT model
    ├── gui.py              Desktop app
    ├── generate.py         Text generation and sampling, also usable from the command line
    ├── train.py            Training loop
    ├── import_gpt2.py      Loads OpenAI's GPT-2 weights into the model
    ├── download_data.py    Downloads Wikipedia from Hugging Face
    ├── prepare_data.py     Tokenizes and splits the data
    ├── data_loader.py      Batches of token blocks for training
    ├── model_summary.py    Layer summary, parameter count and a quick training check
    ├── device.py           Picks the GPU or CPU and the precision
    └── verify_env.py       Checks the installed packages and the GPU
```

All the code has type annotations and passes Pyright's strict mode.

## Credits

- **GPT-2** architecture and weights: OpenAI, *Language Models are Unsupervised Multitask Learners* (2019).
  The weights come from [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) on Hugging Face
  and are released under the MIT License.
- **Training data:** the [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) dataset
  (English, November 2023). Wikipedia text is licensed under CC BY-SA 4.0.
- **Tokenizer:** GPT-2's byte-level BPE, loaded with Hugging Face [tokenizers](https://github.com/huggingface/tokenizers).
