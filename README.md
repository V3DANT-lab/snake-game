# 🐍 Nokia Snake – Hand Controlled

A retro Nokia-style Snake game that you steer **with your index finger** in
front of your webcam — no keyboard needed (arrows work as a backup).

One single Pygame window — **everything happens on the camera picture**:

```
┌────────────────────────────────────────────┐
│  Live webcam feed (640×480), mirrored      │
│  🔴 red dot  = index fingertip             │
│  🟡 yellow   = index PIP joint             │
│  + translucent hand skeleton + zone guides │
│                                            │
│  Snake game drawn ON TOP of the camera:    │
│  rounded snake (circles, gradient + eyes), │
│  Score / Hi / Level / Combo — all on camera│
└────────────────────────────────────────────┘
```

---

## ⚡ Turbo Edition features

- **Combo multiplier** — eat another apple within 4 s to chain up to **×5 points**
- **Golden apple** 🌟 — 20% chance to spawn after a bite, worth **50 pts**, blinks and vanishes after 7 s
- **Progressive speed** — every 50 pts = new level; the snake accelerates (150 ms → 70 ms per tick)
- **Particle effects** — juicy bursts on every bite and on game over
- **Pulsing apples & golden sparkles** — food feels alive
- **Procedural sound effects** — beeps synthesized at runtime, no asset files
- **Pause** — press **P**
- **Persistent high score** — saved to `nokia_snake_highscore.json`

---

## ✅ What you need

- A webcam (built-in or USB)
- Python **3.9 – 3.12** installed
- That's it — everything else is installed below

---

## 🚀 Setup (3 steps)

### Step 1 — Create and activate a virtual environment

Run these commands **inside this project folder**.

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (cmd):**
```bat
python -m venv venv
.\venv\Scripts\activate.bat
```

**macOS / Linux (bash or zsh):**
```bash
python3 -m venv venv
source venv/bin/activate
```

> When it works, your terminal prompt starts with `(venv)`.

### Step 2 — Install the dependencies

With the venv **activated**:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This installs `pygame`, `opencv-python`, `mediapipe`, and `numpy`
(plus their helper packages). The versions are pinned and tested together.

> Prefer installing one by one?
> ```bash
> pip install "opencv-python==4.11.0.86" "mediapipe==0.10.21" pygame "numpy<2"
> ```
> ⚠️ MediaPipe must be **0.10.x**. MediaPipe 1.x removed the
> `mp.solutions.hands` API this game uses, and OpenCV must stay on the
> 4.x line so it is compatible with `numpy<2`.

### Step 3 — Run the game

```bash
python snake_hand_game.py
```

A 640×480 window opens: the **camera fills the window** and the Snake game
runs on top of it — score, combo and all messages are drawn on the camera.

---

## 🎮 Controls

### Index finger (the fun way)

Hold up your index finger and move the **fingertip** around in the
camera picture. The picture is split into zones:

```
┌─────────┬─────────┬─────────┐
│         │   UP    │         │
│  LEFT   │ (ny<.35)│  RIGHT  │
│ (nx<.35)├─────────┤ (nx>.65)│
│         │  DOWN   │         │
└─────────┴ (ny>.65)┴─────────┘
        centre = neutral (keep going straight)
```

- **Finger in the left third** → snake turns **left**
- **Finger in the right third** → snake turns **right**
- **Finger in the top third** → snake turns **up**
- **Finger in the bottom third** → snake turns **down**
- **Dead centre** → snake keeps its current direction

Rules the game follows automatically:

- Horizontal zones normally win over vertical ones, **except** when the
  snake is already moving up/down and a vertical zone is active — then
  vertical wins.
- 180° turns are ignored (the snake can never reverse into itself).
- The snake only changes direction on its fixed tick (every 150 ms),
  so hold the zone for a moment.

### Keyboard (backup)

| Key | Action |
|-----|--------|
| Arrow keys | Steer the snake (useful if you have no camera) |
| `P` | Pause / resume |
| `R` | Restart after a game over |
| `Q` | Quit (or click the window ❌ button) |

### Rules

- Eat the 🍎 red apple → **+10 × combo** points and the snake grows.
- Eat quickly in succession → **combo ×2, ×3… up to ×5** (shown in the HUD).
- Catch the 🌟 **golden apple** → **+50 points**, but it disappears after 7 s.
- Every 50 points → **level up**, and the snake speeds up.
- Hit a wall or your own body → **game over**. High score is saved automatically.

---

## 🔧 Troubleshooting

**Camera permission (nothing shows on the left panel)**
- **macOS:** System Settings → Privacy & Security → Camera → enable your
  terminal/IDE (Terminal, VS Code, PyCharm…). Restart the game after
  granting access.
- **Windows:** Settings → Privacy & Security → Camera → allow apps to
  access the camera.
- **Linux:** check the device exists with `ls /dev/video*`. If several
  apps use the camera, close the others (Zoom, Teams, OBS, browsers).
- No camera at all? The game still runs — steer with the **arrow keys**.
  You can also change `CAMERA_DEVICE_INDEX` at the top of
  `snake_hand_game.py` (try `1`) if you have more than one camera.

**MediaPipe install problems on Apple Silicon (M1/M2/M3/M4)**
- Use an **ARM64-native Python** (3.10–3.12), not Rosetta, then:
  ```bash
  python -m pip install --upgrade pip
  pip install "mediapipe==0.10.21"
  ```
- If you see `ERROR: No matching distribution found for mediapipe`,
  your Python is too new — MediaPipe 0.10.21 supports Python 3.9–3.12.
  Install Python 3.12 (`brew install python@3.12`) and recreate the venv:
  ```bash
  /opt/homebrew/bin/python3.12 -m venv venv
  source venv/bin/activate
  ```
- First launch may take a few seconds while MediaPipe warms up. That's
  normal.

**MediaPipe version errors (e.g. `module 'mediapipe' has no attribute 'solutions'`)**
- You installed MediaPipe 1.x. Fix it with:
  ```bash
  pip install "mediapipe==0.10.21" "opencv-python==4.11.0.86" "numpy<2"
  ```

**Game feels too fast / too slow**
- `GAME_TICK_MS` (150 ms start speed) and `MIN_GAME_TICK_MS` (70 ms max speed)
  at the top of `snake_hand_game.py` control the difficulty curve.
  `TICK_ACCEL_MS` sets how much faster each level gets.

**No sound?**
- Sounds are synthesized at runtime; if the audio device is busy the game
  silently continues without sound. Check that your system plays audio.

**Delete the high score**
- Remove `nokia_snake_highscore.json` next to the script.

**Linux: `pygame` window doesn't open over SSH or Wayland issues**
- Run it locally on the machine with the webcam; the game needs a display.

---

## 📁 Project files

| File | Purpose |
|------|---------|
| `snake_hand_game.py` | The complete game (single file) |
| `requirements.txt` | Pinned dependencies (generated via `pip freeze`) |
| `nokia_snake_highscore.json` | Your high score (created automatically) |
| `venv/` | Your virtual environment (created in Step 1) |

Have fun! 🕹️
