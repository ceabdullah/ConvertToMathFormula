# ConvertToMathFormula

Point your phone at math and get a formula back — or record the phone's own
motion and get the formula that describes it.

Two capture paths, because "convert data to a math formula" means different
things depending on where the data comes from:

| Input | What happens | Needs a model? |
| --- | --- | --- |
| **Camera / photo / video frame** | A vision-language model transcribes the math *in* the picture | Yes |
| **Accelerometer / gyroscope / orientation** | A curve fitter finds the closed form that reproduces the *signal* | No — pure local math |

```
Camera  →  \int_0^1 x^2\,dx = \frac{1}{3}
Motion  →  |a|(t) = 0.6182\sin(2\pi \cdot 0.8003t + 1.165) + 9.808
```

The second line is real output: a phone swinging on a cord, fitted back to
0.8003 Hz from a 0.8 Hz motion.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env          # paste your key in
python -m mathformula.server  # http://127.0.0.1:8080
```

Open `http://127.0.0.1:8080`. For a real phone, see [Running on your phone](#running-on-your-phone) —
browsers only expose the camera and motion sensors in a **secure context**.

There is also a CLI:

```bash
python -m mathformula "the integral of x squared from 0 to 1"
python -m mathformula --image whiteboard.jpg
cat problem.txt | python -m mathformula
```

## Running on your phone

`getUserMedia` and `DeviceMotionEvent` are blocked outside a secure context, so
a plain `http://192.168.x.x` address will show the page but every capture will
fail. Serve it over TLS:

```bash
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout dev-key.pem -out dev-cert.pem -subj "/CN=$(hostname -I | awk '{print $1}')" \
  -addext "subjectAltName=IP:$(hostname -I | awk '{print $1}')"

python -m mathformula.server --host 0.0.0.0 --tls-cert dev-cert.pem --tls-key dev-key.pem
```

The server prints the LAN URL to open. A self-signed certificate makes the
phone show a warning you have to accept once — fine for your own network, not
for anything public. `--host 0.0.0.0` exposes the server to everyone on the
network, and it has no authentication, so only do that on a network you trust.

On iOS, motion access needs an explicit tap-triggered grant; the app requests it
when you start a recording. If you deny it, Safari will not ask again until you
clear the site's settings.

## Camera mode

Live preview with front/rear switching, plus picking an existing image or video
from the library. For a video you get a scrubber — seek to the frame with the
equation and convert just that frame. Frames are downscaled to 1280px and sent
as JPEG, which keeps the request small enough to be quick over mobile data.

Output can be LaTeX, AsciiMath, or MathML, and you can pass a hint
("only the boxed equation") when a photo contains more than one thing.

## Motion mode

Pick a sensor and a channel, record for 3–30 seconds, and the signal is fitted
against five candidate models:

| Model | Form | Shows up when |
| --- | --- | --- |
| constant | `c` | phone at rest |
| linear | `at + b` | steady drift |
| quadratic | `at² + bt + c` | constant acceleration — a drop, a throw |
| exponential | `Ae^{kt} + C` | a damping or settling motion |
| sinusoid | `A sin(2πft + φ) + C` | a swing, a spin, a vibration |

The winner is whichever has the highest R², with one rule: a more complex model
has to beat the constant baseline by a real margin, so a flat signal reports
`c` rather than a spurious 5-parameter fit. Losing candidates are listed under
the result, and the chart overlays the measured signal against the fitted curve
so you can see whether the formula actually tracks the data.

Sampling from phone sensors is irregular — browsers coalesce and drop
`devicemotion` events — so the frequency search fits candidates by least squares
against the real timestamps instead of assuming a uniform grid. Timestamps are
shifted so `t = 0` is the first sample, which means the phase and constant terms
are relative to when you started recording, not to any absolute clock.

**Things worth trying:** rest it on a table (constant, ≈9.81), swing it on a
cord (sinusoid — the frequency is your pendulum's), spin it on a smooth surface
(gyroscope, constant then exponential as friction wins), drop it a short way
onto something soft (quadratic).

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `NVIDIA_API_KEY` | — | Required for camera mode only |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | Point at a NIM you run yourself |
| `NVIDIA_MODEL` | `nvidia/cosmos3-nano-reasoner` | Any vision-capable model id |

Server flags: `--host`, `--port`, `--model`, `--base-url`, `--timeout`,
`--tls-cert`, `--tls-key`, `-v`.

### Self-hosted NIM

A NIM you run yourself serves an OpenAI-compatible API on port 8000 and takes
**no** `Authorization` header, so no key is needed:

```bash
docker run -it --rm --gpus all --ipc host --shm-size=32GB \
  -e NGC_API_KEY -v "$LOCAL_NIM_CACHE:/opt/nim/.cache" -u $(id -u) \
  -p 8000:8000 nvcr.io/nim/nvidia/cosmos3-reasoner:latest

python -m mathformula.server --base-url http://127.0.0.1:8000/v1
```

The app detects a local endpoint and stops requiring a key; the status pill
reads "local NIM".

### On the default model

The default is `nvidia/cosmos3-nano-reasoner` because that is what this project
was set up against, but know what it is: NVIDIA describes Cosmos3-Nano as a
model for **physical AI and robotics** — spatial, temporal and physics reasoning
for embodied agents. Transcribing an equation is within reach for a
vision-language reasoner, but it is not trained for math OCR, and a model aimed
at document or formula recognition will likely do better on dense handwriting.

Nothing in the code is Cosmos-specific. Any model on an OpenAI-compatible
endpoint that accepts `image_url` parts works — swap it with `--model`.

Motion mode never calls a model at all, so it works with no key and no network.

## Security

The browser never sees the API key. The page posts captures to this server, and
the server makes the upstream call — that is the main reason there is a backend
at all. Keys are redacted from every error path, `.env` is gitignored, and the
static handler refuses paths that escape the web root. There is no
authentication on the server itself, so treat `--host 0.0.0.0` as
"anyone on this network can use my API quota".

## Architecture

```
web/                    vanilla JS, no CDN — works offline on a LAN
  index.html app.js styles.css
mathformula/
  server.py             static files + /api/convert/{image,sensor}
  client.py             OpenAI-compatible chat client, retries, key redaction
  convert.py            image encoding, prompting, output cleanup
  sensors.py            least-squares model fitting  (no dependencies)
  cli.py                terminal entry point
```

`sensors.py` implements its own normal-equations solver and Gaussian
elimination rather than pulling in NumPy, so the whole project needs only
`requests` — and motion mode has no dependencies at all.

## API

```
GET  /api/health            → {model, self_hosted, vision_ready, key_configured}
POST /api/convert/image     {image: "data:image/jpeg;base64,…", format, note}
                            → {formula, raw, format}
POST /api/convert/sensor    {samples: [{t, x, y, z}], channel}
                            → {formula, fit: {best, candidates, …}}
```

`t` is in milliseconds. `channel` is `magnitude`, `x`, `y`, or `z`.
Errors: `400` bad input, `422` no math in the frame, `502` upstream failure,
`503` missing or rejected key.

## Tests

```bash
python -m unittest discover -s tests -t .
```

114 tests, no network and no dependencies beyond `requests`. The fitters are
checked by generating signals with known parameters — a 1.2 Hz sinusoid with
jittered sampling, a `-4.9t²` free fall, a `5e^{-1.4t}` decay — and asserting
the recovered coefficients match. The HTTP layer is stubbed, so the suite covers
auth failures, retries, path traversal, and key-leak regressions without
spending API credits.

## Status

Motion mode is verified end to end against the running server, including the
0.8 Hz pendulum above. Camera mode is verified against a stubbed transport but
has **not** been run against the live hosted endpoint — the environment it was
built in blocks outbound access to `integrate.api.nvidia.com`. First run from a
network that can reach it, or against a local NIM, is the real smoke test.
