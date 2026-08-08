# ConvertToMathFormula

Convert math — from a photo of a whiteboard or textbook, or from a plain-English
description — into LaTeX, AsciiMath, or MathML, using a vision-language model on
[NVIDIA NIM](https://build.nvidia.com).

```
$ mathformula "the integral of x squared from 0 to 1"
\int_0^1 x^2\,dx

$ mathformula --image whiteboard.jpg
E = mc^2

$ mathformula --image scan.png --format mathml
<math><mi>a</mi><mo>+</mo><mi>b</mi></math>
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env      # then paste your key into .env
```

Get a key from [build.nvidia.com](https://build.nvidia.com) → Account → API Keys.
`.env` is gitignored; a real key must never be committed. A real environment
variable always wins over `.env`, so `export NVIDIA_API_KEY=...` also works.

## Usage

```bash
python -m mathformula "quadratic formula"
python -m mathformula --image equation.png
cat problem.txt | python -m mathformula
```

| Flag | Meaning |
| --- | --- |
| `-i, --image PATH` | Image of the math (png/jpeg/gif/webp) |
| `-f, --format` | `latex` (default), `asciimath`, or `mathml` |
| `-m, --model` | Model id; overrides `$NVIDIA_MODEL` |
| `--raw` | Print the reply verbatim, skipping fence/delimiter cleanup |
| `--timeout` | Per-request timeout in seconds (default 60) |

Text and `--image` can be combined — the text is passed as extra context
("only the second line", "this is a chemistry equation").

Exit codes: `0` success, `1` API or input error, `2` nothing to convert,
`3` no math found in the input.

### As a library

```python
from mathformula import convert

latex = convert(text="sum of 1 over n squared from n=1 to infinity")
latex = convert(image_path="board.jpg", output_format="latex")
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `NVIDIA_API_KEY` | — | Required |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | Point at a self-hosted NIM |
| `NVIDIA_MODEL` | `nvidia/cosmos3-nano-reasoner` | Any vision-capable model id |

### On the default model

The default is `nvidia/cosmos3-nano-reasoner` because that is the model this
project was set up against. Be aware of what it is: NVIDIA describes Cosmos3-Nano
as a model for **physical AI and robotics** — spatial, temporal, and physics
reasoning for embodied agents. It is a vision-language reasoner, so transcribing
an equation is within reach, but it is not trained specifically for math OCR, and
a model targeted at document or formula recognition will likely transcribe dense
handwriting more accurately.

The model is a one-flag change — `--model` or `$NVIDIA_MODEL` — so benchmark a
couple against your own images before settling. Nothing in the code is
Cosmos-specific; any model on the OpenAI-compatible endpoint that accepts
`image_url` parts will work.

## How it works

Three small pieces:

- `mathformula/client.py` — a thin `requests` wrapper over the OpenAI-compatible
  `/chat/completions` endpoint. Retries 429s and 5xxs with exponential backoff,
  honours `Retry-After`, and redacts the key from every error message.
- `mathformula/convert.py` — encodes images as base64 data URIs, builds the
  prompt, and cleans the model's reply (models wrap answers in ``` fences and
  `$$` delimiters no matter how firmly you ask them not to).
- `mathformula/cli.py` — argument parsing, `.env` loading, stdin piping.

Reasoning models sometimes emit a `<think>…</think>` block or return the answer
in `reasoning_content` instead of `content`; both are handled.

## Tests

```bash
python -m unittest discover -s tests -t .
```

50 tests, no network and no dependencies beyond `requests` — the HTTP layer is
stubbed, so the suite covers auth failures, retry and backoff behaviour, response
shape variants, image encoding, and output cleanup without spending API credits.

## Status

The client is written against NVIDIA's documented OpenAI-compatible API shape and
verified end-to-end against a stubbed transport. It has **not** yet been run
against the live endpoint — the environment it was developed in blocks outbound
access to `integrate.api.nvidia.com`. First run from a machine with network
access is the real smoke test:

```bash
python -m mathformula "one plus one"
```

If the model id has changed or your key lacks access, the error message will say
which.
