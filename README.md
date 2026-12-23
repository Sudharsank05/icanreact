# icanreact (u-can-react)

Make a face at your webcam, get a matching meme floating above your head, and send it straight into Google Meet, Zoom, or Discord.

I built this from scratch to actually understand how real-time computer vision apps work under the hood instead of just running someone else's script. It's heavily inspired by [gazijarin/itsgiving](https://github.com/gazijarin/itsgiving), split into six small Python files so each piece is easy to read, run, and tweak on its own.

## How it works

Every frame from your webcam runs through one loop:

1. **Capture** — OpenCV reads a frame and mirrors it.
2. **Track** — MediaPipe (`FaceLandmarker` + `HandLandmarker`) finds face landmarks, 52 expression blendshapes, and up to two hands.
3. **Decide** — `reactions.py` runs priority-ordered geometry/blendshape rules and stabilizes the result (3 consecutive frames to turn on, 0.8s minimum hold so memes don't flicker).
4. **Overlay** — `overlay.py` scales the matching PNG, JPEG, or animated GIF to your face width, smooths its movement, clips it at screen edges, and alpha-blends it above your forehead.
5. **Output** — `main.py` sends the clean frame (no debug text) to OBS Virtual Camera and shows a separate preview window with FPS and hotkeys.

Everything runs locally on your machine. No webcam frames leave your laptop.

## Project layout

| File | What it does |
| --- | --- |
| `camera.py` | Basic webcam test loop (mirroring, smoothed FPS, clean shutdown) |
| `tracker.py` | Wraps MediaPipe face & hand tracking in `VIDEO` mode |
| `overlay.py` | Loads PNG/JPG/GIF assets, handles time-based GIF playback, clipping, and alpha blending |
| `reactions.py` | 15 reaction rules, head-turn ratio, rolling motion window for `spin`, grace cache for `hands_over_face`, and flicker stabilizer |
| `calibrate.py` | Records 7 seconds of your neutral face and saves median baselines to `baseline.json` |
| `main.py` | Wires everything together with CLI flags, hotkeys, and optional virtual camera output |

Each module can also be run on its own (for example `python tracker.py` or `python reactions.py`) while testing or tuning thresholds.

## Setup

Use **Python 3.11 or 3.12**. Python 3.13 won't work with this MediaPipe pin.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "mediapipe==0.10.21" "numpy<2" "opencv-contrib-python<4.11" pillow pyvirtualcam
```

Keep those three pins together. MediaPipe `0.10.30+` can crash on startup on macOS, `0.10.21` needs NumPy `1.x`, and OpenCV `4.11+` pulls in NumPy `2.x`.

*(If `ModuleNotFoundError: No module named 'mediapipe'` shows up even with `.venv` active, check `which python` — a shell alias like `alias python=/usr/local/bin/python3` can override your venv.)*

### Download MediaPipe models

Grab the two official `.task` files into `models/`:

```bash
mkdir -p models
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

### Virtual camera setup (macOS)

For Google Meet, Zoom, or Discord:

1. Install **OBS Studio** (`brew install --cask obs`).
2. Open OBS once and click **Start Virtual Camera**.
3. Approve the macOS System Extension prompt in System Settings (restart if asked).
4. Click **Stop Virtual Camera** and **quit OBS completely (`Cmd + Q`)**.

You don't add any source inside OBS. If you leave OBS open and broadcasting, it locks the virtual camera endpoint and `VideoCapture(0)` can end up reading the OBS logo or a black screen instead of your real webcam.

## Running it

Preview only (no OBS needed):

```bash
python main.py --no-vcam
```

Run with virtual camera output (pass `--camera 1` or `2` if index `0` grabs OBS):

```bash
python main.py --camera 1
```

Calibrate to your resting face first (hold neutral for ~7 seconds, writes `baseline.json`):

```bash
python main.py --camera 1 --calibrate
```

Then in Google Meet, go to **Settings → Video → Camera** and pick **OBS Virtual Camera** (if Chrome doesn't list it, quit Chrome with `Cmd + Q` and reopen it). You can also test quickly in macOS Photo Booth under **Camera → OBS Virtual Camera**.

### CLI flags

- `--camera <index>` — webcam index (default `0`)
- `--no-vcam` — skip virtual camera, preview window only
- `--calibrate` — run 7s neutral-face calibration before starting
- `--assets <dir>` — path to meme folder (default `assets`)
- `--baseline <file>` — path to baseline JSON (default `baseline.json`)

### Controls

- `q` — quit
- `d` — toggle the HUD on your preview window (Meet never sees the HUD)
- `c` — recalibrate live
- `1–9`, `0`, `-`, `=`, `[`, `]`, `\` — manually trigger any meme for 2 seconds

## Reactions

| Key | Reaction | Asset | How to trigger |
| --- | --- | --- | --- |
| `1` | `hands_over_face` | `cover_nose.jpeg` | Cup both hands over your nose/mouth |
| `2` | `heart_hands` | `heart.jpeg` | Two-hand heart (thumb tips and index tips together) |
| `3` | `timeout` | `time_out.jpeg` | Referee T-shape with both hands |
| `4` | `crashing_out` | `crashing_out.jpeg` | Both hands wide above chin + open mouth |
| `5` | `dance` | `dance.jpeg` | Both hands wide above chin (mouth closed or smiling) |
| `6` | `nose_pinch` | `nose_closed.gif` | Pinch thumb + index near your nose |
| `7` | `flirty` | `flirty.jpeg` | Index finger near mouth + smile (or wink + smile) |
| `8` | `hand_up` | `hand_up.jpeg` | Raise one open hand above your chin |
| `9` | `spin` | `spin.gif` | Move your head in a fast circle |
| `0` | `talking_to_wall` | `talking_to_wall.gif` | Turn your head sharply left or right |
| `-` | `gasp` | `open_mouth.jpeg` | Wide open mouth + wide eyes or raised brows |
| `=` | `tongue_out` | `tongue_out.jpeg` | Open mouth + lower lip drop |
| `[` | `mouth` | `mouth.png` | Frown, or raised brows + mouth stretch |
| `]` | `disgust` | `disgusted.jpeg` | Scrunch your nose |
| `\` | `side_eye` | `suspicious.jpeg` | Look hard left or right |

`baseline.json` is optional — if it's missing, default thresholds are used. If a reaction feels too sensitive or too stubborn on your webcam, run `python reactions.py` to watch live blendshape scores and tweak the threshold in `reactions.py`.

## Troubleshooting

- **Preview shows the OBS logo or a black screen:** Quit OBS (`Cmd + Q`) and run with `--camera 1` (or `--camera 2`).
- **`ValueError: unexpected frame shape: (720, 1280, 3) != (1080, 1920, 3)`:** Already handled in `main.py` — the outgoing RGB frame is resized to match `vcam.width` and `vcam.height`.
- **Adding your own meme:** Drop a `.png`, `.jpg`, `.jpeg`, or `.gif` into `assets/`, add a rule in `reactions.py`, and map its filename stem in `REACTION_TO_ASSET` inside `main.py`.

## Credits & License

My code in this repo is licensed under the [MIT License](LICENSE).

- Inspired by [gazijarin/itsgiving](https://github.com/gazijarin/itsgiving) (MIT License, Copyright © Gazi Jarin).
- The meme files currently in `assets/` came from `gazijarin/itsgiving` as placeholders while building this. Original meme images and GIFs belong to their respective creators.
