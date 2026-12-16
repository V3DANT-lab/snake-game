#!/usr/bin/env python3
"""Nokia Snake - Hand Controlled (Turbo Edition).

A single 640x480 Pygame window showing the live, mirrored webcam feed.
The Snake game is rendered directly ON TOP of the camera picture and all
text (score, high score, level, combo, game over) is drawn on the camera.

On the camera you can see:
    * A RED dot (radius 15) on the index fingertip (landmark 8).
    * A YELLOW dot (radius 10) on the index PIP joint (landmark 6).
    * A translucent hand skeleton and faint zone guide lines.
    * The snake game with a translucent dark scrim for readability.

Gameplay features (Turbo Edition):
    * Combo multiplier  - eat quickly in succession for up to x5 points.
    * Golden apple      - spawns randomly, worth 50 points, expires and blinks.
    * Progressive speed - every 50 points raises the level and the snake speed.
    * Particle effects  - juicy bursts when eating and dying.
    * Procedural sound  - beeps synthesized at runtime (no asset files).
    * Pause             - press P.
    * High score        - persisted to a local JSON file.

The snake is steered by holding the index finger inside one of the control
zones of the camera picture (left/centre/right x top/middle/bottom).
Zone logic - not raw pixel deltas - keeps the steering jitter-free.

Keys:
    R       restart the round (after a game over)
    P       pause / resume
    Q       quit
    Arrows  emergency fallback steering (e.g. when no camera is present)
"""

from __future__ import annotations

import json
import math
import os
import random
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pygame

# ---------------------------------------------------------------------------
# Window layout (the camera feed fills the whole window; the game is an
# overlay drawn on top of the camera picture)
# ---------------------------------------------------------------------------
WINDOW_WIDTH: int = 640
WINDOW_HEIGHT: int = 480
WINDOW_TITLE: str = "Nokia Snake - Hand Controlled"
TARGET_FPS: int = 60

CAMERA_DEVICE_INDEX: int = 0
CAMERA_REQUEST_WIDTH: int = 640
CAMERA_REQUEST_HEIGHT: int = 480

# Translucent dark scrim between camera picture and game for readability.
SCRIM_COLOR: Tuple[int, int, int, int] = (0, 0, 0, 90)

# ---------------------------------------------------------------------------
# Hand tracking
# ---------------------------------------------------------------------------
HAND_DETECTION_INTERVAL: int = 2  # run MediaPipe on every 2nd frame only
HAND_MAX_NUM: int = 1
HAND_DETECTION_CONFIDENCE: float = 0.6
HAND_TRACKING_CONFIDENCE: float = 0.5

LANDMARK_INDEX_TIP: int = 8  # index fingertip
LANDMARK_INDEX_PIP: int = 6  # index PIP joint

FINGERTIP_DOT_RADIUS: int = 15
FINGERTIP_DOT_COLOR: Tuple[int, int, int] = (255, 0, 0)  # red
FINGERTIP_DOT_OUTLINE: Tuple[int, int, int] = (255, 255, 255)
PIP_DOT_RADIUS: int = 10
PIP_DOT_COLOR: Tuple[int, int, int] = (255, 255, 0)  # yellow

SKELETON_COLOR: Tuple[int, int, int, int] = (120, 255, 120, 70)
SKELETON_LINE_WIDTH: int = 2

# Normalized (0.0-1.0) zone thresholds for fingertip steering.
ZONE_LEFT_THRESHOLD: float = 0.35
ZONE_RIGHT_THRESHOLD: float = 0.65
ZONE_TOP_THRESHOLD: float = 0.35
ZONE_BOTTOM_THRESHOLD: float = 0.65
# Faint guide lines where the zones are, drawn on the camera picture.
ZONE_LINE_COLOR: Tuple[int, int, int, int] = (255, 255, 255, 36)
ZONE_LINE_WIDTH: int = 1

# ---------------------------------------------------------------------------
# Snake game core
# ---------------------------------------------------------------------------
CELL_SIZE: int = 32
GRID_COLS: int = 20  # 20 * 32 px = 640 px window width
GRID_ROWS: int = 15  # 15 * 32 px = 480 px window height
GAME_TICK_MS: int = 150  # starting tick; the snake advances every tick
INITIAL_SNAKE_LENGTH: int = 4
SCORE_PER_FOOD: int = 10

# ---------------------------------------------------------------------------
# Turbo Edition: progression, combo, power-ups
# ---------------------------------------------------------------------------
LEVEL_SCORE_THRESHOLD: int = 50  # score needed per level
TICK_ACCEL_MS: int = 8  # tick gets this much faster per level
MIN_GAME_TICK_MS: int = 70  # speed cap

COMBO_WINDOW_MS: int = 4000  # eat again within this window to keep the combo
MAX_COMBO_MULTIPLIER: int = 5

GOLDEN_APPLE_CHANCE: float = 0.20  # chance that an eaten apple spawns a golden one
GOLDEN_APPLE_SCORE: int = 50
GOLDEN_APPLE_LIFETIME_MS: int = 7000
GOLDEN_APPLE_BLINK_MS: int = 2000  # blink during the final stretch

# Particles (all timing/values per millisecond).
PARTICLE_COUNT_EAT: int = 14
PARTICLE_COUNT_DEATH: int = 40
PARTICLE_LIFETIME_MS: int = 600
PARTICLE_BASE_RADIUS: float = 3.0
PARTICLE_BASE_SPEED: float = 0.15  # px per ms

# ---------------------------------------------------------------------------
# Directions
# ---------------------------------------------------------------------------
DIR_UP: Tuple[int, int] = (0, -1)
DIR_DOWN: Tuple[int, int] = (0, 1)
DIR_LEFT: Tuple[int, int] = (-1, 0)
DIR_RIGHT: Tuple[int, int] = (1, 0)
OPPOSITE_DIRECTION = {
    DIR_UP: DIR_DOWN,
    DIR_DOWN: DIR_UP,
    DIR_LEFT: DIR_RIGHT,
    DIR_RIGHT: DIR_LEFT,
}

STATE_PLAYING: str = "playing"
STATE_GAME_OVER: str = "game_over"

# ---------------------------------------------------------------------------
# Snake look (overlapping circles + gradient)
# ---------------------------------------------------------------------------
SNAKE_SEGMENT_RADIUS: int = CELL_SIZE // 2 + 2  # > half the cell => overlap
SNAKE_HEAD_RADIUS: int = CELL_SIZE // 2 + 5
SNAKE_HEAD_COLOR: Tuple[int, int, int] = (90, 255, 90)  # bright green
SNAKE_TAIL_COLOR: Tuple[int, int, int] = (0, 80, 0)  # dark green
SNAKE_OUTLINE_COLOR: Tuple[int, int, int] = (0, 0, 0)  # readability on camera
SNAKE_OUTLINE_EXTRA: int = 2  # outline extends this many px beyond the body
SNAKE_GLOW_COLOR: Tuple[int, int, int] = (90, 255, 90)
SNAKE_GLOW_EXTRA: int = 9  # glow extends this many px beyond the head
SNAKE_GLOW_ALPHA: int = 60
SNAKE_TAIL_MIN_RADIUS: int = 6  # tapered tail tip radius in px
SNAKE_ALT_DARKEN: float = 0.85  # alternating segment shading
SNAKE_SHEEN_MIN_RADIUS: int = 8  # segments smaller than this skip the sheen
SNAKE_SHEEN_MIX: float = 0.25  # sheen highlight mix towards white
SNAKE_DEATH_DIM: float = 0.55  # body brightness multiplier when dead

# Tongue flick / mouth / dead eyes
TONGUE_COLOR: Tuple[int, int, int] = (255, 100, 120)
TONGUE_LENGTH: int = 12
TONGUE_WIDTH: int = 3
TONGUE_FORK: int = 4
TONGUE_PERIOD_MS: int = 2400  # tongue flicks once per period
TONGUE_OUT_MS: int = 350  # how long each flick stays out
MOUTH_COLOR: Tuple[int, int, int] = (40, 20, 20)
MOUTH_RANGE_CELLS: float = 2.5  # mouth opens within this many cells of food
DEAD_EYE_COLOR: Tuple[int, int, int] = (20, 20, 20)
DEAD_EYE_SIZE: int = 5  # half-size of the X drawn for dead eyes
EYE_GLINT_COLOR: Tuple[int, int, int] = (255, 255, 255)
EYE_GLINT_RADIUS: int = 1
SNAKE_OUTLINE_WIDTH: int = 1

# Eyes: offsets are ratios of the head radius so they scale with the grid.
EYE_FORWARD_RATIO: float = 0.30  # how far the eyes sit towards the nose
EYE_SIDE_RATIO: float = 0.45  # lateral separation between the eyes
PUPIL_FORWARD_RATIO: float = 0.35  # pupils look into the travel direction
EYE_SCLERA_RADIUS: int = 5
EYE_PUPIL_RADIUS: int = 2
EYE_SCLERA_COLOR: Tuple[int, int, int] = (255, 255, 255)
EYE_PUPIL_COLOR: Tuple[int, int, int] = (0, 0, 0)

# ---------------------------------------------------------------------------
# Food
# ---------------------------------------------------------------------------
FOOD_RADIUS: int = 9
FOOD_HIGHLIGHT_RADIUS: int = 3
FOOD_HIGHLIGHT_OFFSET: int = 3
FOOD_PULSE_AMPLITUDE: int = 2  # apple gently breathes
FOOD_PULSE_PERIOD_MS: int = 900
FOOD_BODY_COLOR: Tuple[int, int, int] = (220, 40, 40)
FOOD_HIGHLIGHT_COLOR: Tuple[int, int, int] = (255, 160, 160)
FOOD_GLOW_COLOR: Tuple[int, int, int] = (255, 120, 120)
FOOD_GLOW_EXTRA: int = 6  # glow extends this many px beyond the apple
FOOD_GLOW_ALPHA: int = 70
FOOD_LEAF_COLOR: Tuple[int, int, int] = (60, 170, 60)
FOOD_STEM_COLOR: Tuple[int, int, int] = (92, 58, 28)
FOOD_STEM_LENGTH: int = 7
FOOD_STEM_WIDTH: int = 3
FOOD_STEM_TILT: int = 2

GOLDEN_BODY_COLOR: Tuple[int, int, int] = (255, 200, 0)
GOLDEN_HIGHLIGHT_COLOR: Tuple[int, int, int] = (255, 250, 180)
GOLDEN_SPARK_COLOR: Tuple[int, int, int] = (255, 255, 120)
GOLDEN_SPARK_RADIUS: int = 3
GOLDEN_SPARK_DISTANCE: int = 13

# ---------------------------------------------------------------------------
# Colours and text layout (all text is drawn on the camera picture)
# ---------------------------------------------------------------------------
COLOR_GRID_LINE: Tuple[int, int, int, int] = (255, 255, 255, 26)
COLOR_SCORE_TEXT: Tuple[int, int, int] = (120, 255, 120)
COLOR_HI_TEXT: Tuple[int, int, int] = (240, 240, 130)
COLOR_LEVEL_TEXT: Tuple[int, int, int] = (130, 190, 255)
COLOR_COMBO_TEXT: Tuple[int, int, int] = (255, 210, 0)
COLOR_COMBO_DIM: Tuple[int, int, int] = (150, 125, 30)
COLOR_HINT_TEXT: Tuple[int, int, int] = (200, 255, 200)
COLOR_CAMERA_ERROR: Tuple[int, int, int] = (230, 90, 90)
COLOR_OVERLAY_BLACK: Tuple[int, int, int, int] = (0, 0, 0, 170)
COLOR_GAME_OVER_TEXT: Tuple[int, int, int] = (255, 80, 80)
COLOR_HIGHSCORE_TEXT: Tuple[int, int, int] = (255, 215, 0)
COLOR_PAUSED_TEXT: Tuple[int, int, int] = (120, 200, 255)
COLOR_MENU_TEXT: Tuple[int, int, int] = (240, 240, 240)
COLOR_TEXT_SHADOW: Tuple[int, int, int] = (0, 0, 0)  # outline for readability
TEXT_SHADOW_OFFSET: int = 2

FONT_SIZE_SMALL: int = 22
FONT_SIZE_SCORE: int = 26
FONT_SIZE_TITLE: int = 44
FONT_SIZE_MENU: int = 28

TEXT_OFFSET_X: int = 12
TEXT_OFFSET_Y: int = 8
TEXT_LINE_STEP_Y: int = 30
HINT_TEXT_OFFSET_Y: int = WINDOW_HEIGHT - 30

GAME_OVER_TITLE_Y: int = 110
GAME_OVER_SCORE_Y: int = 175
GAME_OVER_HIGHSCORE_Y: int = 215
GAME_OVER_RESTART_Y: int = 265
GAME_OVER_QUIT_Y: int = 305
PAUSED_TEXT_Y: int = 200

# ---------------------------------------------------------------------------
# Audio (procedural - synthesized at startup, no asset files)
# ---------------------------------------------------------------------------
AUDIO_SAMPLE_RATE: int = 22050
AUDIO_VOLUME: float = 0.25
EAT_TONE_HZ: int = 660
EAT_TONE_SECONDS: float = 0.09
GOLDEN_TONE_HZ: int = 990
GOLDEN_TONE_SECONDS: float = 0.16
GAME_OVER_TONE_HZ: int = 180
GAME_OVER_TONE_SECONDS: float = 0.5

# ---------------------------------------------------------------------------
# High score persistence
# ---------------------------------------------------------------------------
HIGHSCORE_FILENAME: str = "nokia_snake_highscore.json"
HIGHSCORE_KEY: str = "high_score"


def _lerp_color(
    start: Tuple[int, int, int], end: Tuple[int, int, int], t: float
) -> Tuple[int, int, int]:
    """Linearly interpolate between two RGB colours.

    Args:
        start: Colour at ``t == 0.0``.
        end: Colour at ``t == 1.0``.
        t: Interpolation factor, clamped by the caller to 0.0-1.0.

    Returns:
        The interpolated ``(r, g, b)`` colour.
    """
    red = int(start[0] + (end[0] - start[0]) * t)
    green = int(start[1] + (end[1] - start[1]) * t)
    blue = int(start[2] + (end[2] - start[2]) * t)
    return (red, green, blue)


def _cell_center(cell: Tuple[int, int]) -> Tuple[int, int]:
    """Convert a grid cell to a pixel centre in the window.

    Args:
        cell: ``(col, row)`` grid coordinates.

    Returns:
        Pixel ``(x, y)`` of the cell centre.
    """
    return (
        cell[0] * CELL_SIZE + CELL_SIZE // 2,
        cell[1] * CELL_SIZE + CELL_SIZE // 2,
    )


def _multiply_color(
    color: Tuple[int, int, int], factor: float
) -> Tuple[int, int, int]:
    """Scale a colour's brightness by ``factor`` (1.0 = unchanged).

    Args:
        color: The ``(r, g, b)`` colour to scale.
        factor: Brightness multiplier, clamped implicitly at 0.0+.

    Returns:
        The scaled ``(r, g, b)`` colour.
    """
    return (
        max(0, min(255, int(color[0] * factor))),
        max(0, min(255, int(color[1] * factor))),
        max(0, min(255, int(color[2] * factor))),
    )


def _mix_with_white(
    color: Tuple[int, int, int], amount: float
) -> Tuple[int, int, int]:
    """Mix a colour towards white by ``amount`` (0.0 = unchanged, 1.0 = white).

    Args:
        color: The ``(r, g, b)`` colour to mix.
        amount: Mix amount between 0.0 and 1.0.

    Returns:
        The mixed ``(r, g, b)`` colour.
    """
    return (
        int(color[0] + (255 - color[0]) * amount),
        int(color[1] + (255 - color[1]) * amount),
        int(color[2] + (255 - color[2]) * amount),
    )


def _head_look(
    points: List[Tuple[int, int]], fallback_direction: Tuple[int, int]
) -> Tuple[float, float]:
    """Compute the unit vector the head is looking in.

    Uses the interpolated head/neck vector so the face glides through
    turns; falls back to the current grid direction when it is not
    available (e.g. a single-segment snake).

    Args:
        points: Interpolated segment positions, head first.
        fallback_direction: Grid direction used when the vector is zero.

    Returns:
        A unit ``(x, y)`` look vector.
    """
    if len(points) >= 2:
        delta_x = points[0][0] - points[1][0]
        delta_y = points[0][1] - points[1][1]
        distance = math.hypot(delta_x, delta_y)
        if distance > 0.001:
            return (delta_x / distance, delta_y / distance)
    return (float(fallback_direction[0]), float(fallback_direction[1]))


def _blit_glow(
    surface: pygame.Surface,
    center: Tuple[int, int],
    radius: int,
    color: Tuple[int, int, int],
    alpha: int,
) -> None:
    """Blit a soft translucent glow disc behind an object.

    Args:
        surface: The window surface to draw on.
        center: Pixel centre of the glow.
        radius: Glow radius in pixels.
        color: Glow colour.
        alpha: Transparency from 0 (invisible) to 255 (opaque).
    """
    glow = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
    pygame.draw.circle(glow, (*color, alpha), (radius, radius), radius)
    surface.blit(glow, (center[0] - radius, center[1] - radius))


def _dim_color(
    color: Tuple[int, int, int], fade: float
) -> Tuple[int, int, int]:
    """Fade a colour towards black by ``fade`` (0.0 = unchanged, 1.0 = black)."""
    return (
        int(color[0] * (1.0 - fade)),
        int(color[1] * (1.0 - fade)),
        int(color[2] * (1.0 - fade)),
    )


def _synth_tone(
    frequency_hz: float, duration_s: float, volume: float
) -> Optional[pygame.mixer.Sound]:
    """Synthesize a simple decaying sine beep at runtime.

    Args:
        frequency_hz: Tone frequency in hertz.
        duration_s: Tone duration in seconds.
        volume: Peak volume between 0.0 and 1.0.

    Returns:
        A Pygame Sound, or ``None`` when audio is unavailable.
    """
    try:
        times = np.linspace(
            0.0, duration_s, int(AUDIO_SAMPLE_RATE * duration_s), endpoint=False
        )
        envelope = np.linspace(1.0, 0.0, times.size) ** 2  # smooth decay
        wave = np.sin(2.0 * np.pi * frequency_hz * times) * envelope * volume
        samples = (wave * 32767.0).astype(np.int16)
        stereo = np.ascontiguousarray(np.column_stack((samples, samples)))
        return pygame.sndarray.make_sound(stereo)
    except Exception:  # noqa: BLE001 - audio must never crash the game
        return None


def _build_sounds() -> Dict[str, Optional[pygame.mixer.Sound]]:
    """Create the game's sound effects procedurally.

    Returns:
        A mapping with optional sounds under the keys ``eat``, ``golden``
        and ``game_over`` (values may be ``None`` if audio is unavailable).
    """
    return {
        "eat": _synth_tone(EAT_TONE_HZ, EAT_TONE_SECONDS, AUDIO_VOLUME),
        "golden": _synth_tone(GOLDEN_TONE_HZ, GOLDEN_TONE_SECONDS, AUDIO_VOLUME),
        "game_over": _synth_tone(
            GAME_OVER_TONE_HZ, GAME_OVER_TONE_SECONDS, AUDIO_VOLUME
        ),
    }


class HandTracker:
    """Detects hand landmarks with MediaPipe and exposes look-up + drawing.

    The tracker is decoupled from the camera: the caller grabs frames with
    OpenCV, mirrors them and hands them to :meth:`process`. Landmark results
    are cached, so the overlay can be redrawn and the last known fingertip
    position reused on frames where detection is skipped (every 2nd frame).
    """

    def __init__(self) -> None:
        """Create the MediaPipe Hands pipeline (one hand, video mode)."""
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=HAND_MAX_NUM,
            min_detection_confidence=HAND_DETECTION_CONFIDENCE,
            min_tracking_confidence=HAND_TRACKING_CONFIDENCE,
        )
        self._landmarks: Optional[List[Tuple[float, float]]] = None

    def process(self, frame_bgr: np.ndarray) -> None:
        """Run detection on one mirrored BGR frame and cache the landmarks.

        Args:
            frame_bgr: BGR frame that has already been mirrored horizontally.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._hands.process(rgb)
        if result.multi_hand_landmarks:
            self._landmarks = [
                (point.x, point.y)
                for point in result.multi_hand_landmarks[0].landmark
            ]
        else:
            self._landmarks = None

    def normalized_point(self, landmark_index: int) -> Optional[Tuple[float, float]]:
        """Return the normalized (0.0-1.0) position of one landmark.

        Args:
            landmark_index: MediaPipe landmark id (8 = index fingertip).

        Returns:
            ``(nx, ny)`` in mirrored image space, or ``None`` if no hand is
            currently tracked.
        """
        if self._landmarks is None:
            return None
        return self._landmarks[landmark_index]

    def draw_overlay(self, surface: pygame.Surface) -> None:
        """Draw the hand skeleton plus fingertip/PIP dots onto ``surface``.

        Uses the cached landmarks, so the overlay stays visible on frames
        where MediaPipe detection was skipped.

        Args:
            surface: The window surface (the camera fills the window).
        """
        if self._landmarks is None:
            return
        points = [
            (int(nx * WINDOW_WIDTH), int(ny * WINDOW_HEIGHT))
            for nx, ny in self._landmarks
        ]
        skeleton = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        for start, end in mp.solutions.hands.HAND_CONNECTIONS:
            pygame.draw.line(
                skeleton,
                SKELETON_COLOR,
                points[start],
                points[end],
                SKELETON_LINE_WIDTH,
            )
        surface.blit(skeleton, (0, 0))

        fingertip = self.pixel_point(LANDMARK_INDEX_TIP)
        if fingertip is not None:
            pygame.draw.circle(
                surface, FINGERTIP_DOT_COLOR, fingertip, FINGERTIP_DOT_RADIUS
            )
            pygame.draw.circle(
                surface,
                FINGERTIP_DOT_OUTLINE,
                fingertip,
                FINGERTIP_DOT_RADIUS,
                SNAKE_OUTLINE_WIDTH,
            )
        pip_joint = self.pixel_point(LANDMARK_INDEX_PIP)
        if pip_joint is not None:
            pygame.draw.circle(surface, PIP_DOT_COLOR, pip_joint, PIP_DOT_RADIUS)

    def pixel_point(self, landmark_index: int) -> Optional[Tuple[int, int]]:
        """Return a landmark position scaled to the window size.

        Args:
            landmark_index: MediaPipe landmark id.

        Returns:
            Pixel ``(x, y)`` in the window, or ``None`` if no hand is
            currently tracked.
        """
        point = self.normalized_point(landmark_index)
        if point is None:
            return None
        return (int(point[0] * WINDOW_WIDTH), int(point[1] * WINDOW_HEIGHT))

    def close(self) -> None:
        """Release the MediaPipe resources."""
        self._hands.close()


def draw_zone_guides(surface: pygame.Surface) -> None:
    """Draw faint guide lines marking the steering zones on the camera.

    Args:
        surface: The window surface (the camera fills the window).
    """
    guides = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
    for ratio_x in (ZONE_LEFT_THRESHOLD, ZONE_RIGHT_THRESHOLD):
        x = int(ratio_x * WINDOW_WIDTH)
        pygame.draw.line(
            guides, ZONE_LINE_COLOR, (x, 0), (x, WINDOW_HEIGHT), ZONE_LINE_WIDTH
        )
    for ratio_y in (ZONE_TOP_THRESHOLD, ZONE_BOTTOM_THRESHOLD):
        y = int(ratio_y * WINDOW_HEIGHT)
        pygame.draw.line(
            guides, ZONE_LINE_COLOR, (0, y), (WINDOW_WIDTH, y), ZONE_LINE_WIDTH
        )
    surface.blit(guides, (0, 0))


def direction_from_fingertip(
    nx: float, ny: float, current_direction: Tuple[int, int]
) -> Optional[Tuple[int, int]]:
    """Map a normalized fingertip position to a steering direction.

    The camera picture is split into zones: LEFT (``nx < 0.35``), RIGHT
    (``nx > 0.65``), UP (``ny < 0.35``) and DOWN (``ny > 0.65``); everything
    between is neutral. Horizontal zones normally win over vertical ones,
    EXCEPT when the snake already travels vertically and a vertical zone is
    active - then the vertical zone wins. 180-degree reversals are never
    returned.

    Args:
        nx: Normalized fingertip x (0.0 left ... 1.0 right, mirrored view).
        ny: Normalized fingertip y (0.0 top ... 1.0 bottom).
        current_direction: Direction the snake is currently travelling in.

    Returns:
        A requested direction tuple, or ``None`` when no valid change is
        requested.
    """
    horizontal: Optional[Tuple[int, int]]
    if nx < ZONE_LEFT_THRESHOLD:
        horizontal = DIR_LEFT
    elif nx > ZONE_RIGHT_THRESHOLD:
        horizontal = DIR_RIGHT
    else:
        horizontal = None

    vertical: Optional[Tuple[int, int]]
    if ny < ZONE_TOP_THRESHOLD:
        vertical = DIR_UP
    elif ny > ZONE_BOTTOM_THRESHOLD:
        vertical = DIR_DOWN
    else:
        vertical = None

    if horizontal is None and vertical is None:
        return None

    moving_vertically = current_direction in (DIR_UP, DIR_DOWN)
    if moving_vertically:
        priority_order = [vertical, horizontal]
    else:
        priority_order = [horizontal, vertical]

    blocked = OPPOSITE_DIRECTION[current_direction]
    for candidate in priority_order:
        if candidate is not None and candidate != blocked:
            return candidate
    return None


class SnakeGame:
    """Nokia-style grid snake rendered as rounded, overlapping circles.

    The game is an overlay drawn directly on top of the camera picture;
    all score text and menus are drawn on the camera view as well.

    Turbo Edition extras on top of the classic rules: a combo multiplier,
    a golden power apple, progressive speed levels, particle effects,
    procedural sound and a persisted high score.
    """

    def __init__(self) -> None:
        """Create the game state, fonts, sounds and load the high score."""
        self._font_score = pygame.font.Font(None, FONT_SIZE_SCORE)
        self._font_hint = pygame.font.Font(None, FONT_SIZE_SMALL)
        self._font_title = pygame.font.Font(None, FONT_SIZE_TITLE)
        self._font_menu = pygame.font.Font(None, FONT_SIZE_MENU)
        self._sounds = _build_sounds()
        self._high_score = self._load_high_score()

        self.paused: bool = False
        self.state: str = STATE_PLAYING
        self.score: int = 0
        self.snake: List[Tuple[int, int]] = []
        self.direction: Tuple[int, int] = DIR_RIGHT
        self.next_direction: Tuple[int, int] = DIR_RIGHT
        self.food: Optional[Tuple[int, int]] = None
        self._prev_snake: List[Tuple[int, int]] = []
        self.combo_count: int = 0
        self.combo_expire_ms: int = 0
        self.golden_cell: Optional[Tuple[int, int]] = None
        self.golden_expire_ms: int = 0
        self._particles: List[Tuple[float, float, float, float, Tuple[int, int, int], float]] = []
        self.reset()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    @staticmethod
    def _highscore_path() -> str:
        """Return the absolute path of the high-score file.

        Returns:
            Path to the JSON file stored next to this script.
        """
        script_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(script_dir, HIGHSCORE_FILENAME)

    def _load_high_score(self) -> int:
        """Load the persisted high score.

        Returns:
            The stored high score, or 0 when no valid file exists.
        """
        try:
            with open(self._highscore_path(), "r", encoding="utf-8") as handle:
                data = json.load(handle)
            return int(data.get(HIGHSCORE_KEY, 0))
        except (OSError, ValueError, TypeError):
            return 0

    def _save_high_score(self) -> None:
        """Persist the current high score to disk (best effort)."""
        try:
            with open(self._highscore_path(), "w", encoding="utf-8") as handle:
                json.dump({HIGHSCORE_KEY: self._high_score}, handle)
        except OSError:
            pass  # a read-only folder must never crash the game

    @property
    def high_score(self) -> int:
        """The best score achieved so far (persisted between sessions)."""
        return self._high_score

    # ------------------------------------------------------------------
    # Progression helpers
    # ------------------------------------------------------------------
    @property
    def level(self) -> int:
        """Current difficulty level (rises with the score)."""
        return self.score // LEVEL_SCORE_THRESHOLD + 1

    @property
    def current_tick_ms(self) -> int:
        """Current tick duration in ms; shrinks as levels increase."""
        accelerated = GAME_TICK_MS - (self.level - 1) * TICK_ACCEL_MS
        return max(MIN_GAME_TICK_MS, accelerated)

    @property
    def combo_multiplier(self) -> int:
        """Active combo multiplier (1 when no combo is running)."""
        now_ms = pygame.time.get_ticks()
        if self.combo_count > 1 and now_ms < self.combo_expire_ms:
            return min(self.combo_count, MAX_COMBO_MULTIPLIER)
        return 1

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """(Re)start a round: fresh snake, zero score, new food."""
        start_x = GRID_COLS // 4
        start_y = GRID_ROWS // 2
        self.snake = [
            (start_x - offset, start_y) for offset in range(INITIAL_SNAKE_LENGTH)
        ]
        self.direction = DIR_RIGHT
        self.next_direction = DIR_RIGHT
        self.score = 0
        self.state = STATE_PLAYING
        self.paused = False
        self._prev_snake = list(self.snake)
        self.combo_count = 0
        self.combo_expire_ms = 0
        self.golden_cell = None
        self.golden_expire_ms = 0
        self._particles = []
        self._spawn_food()

    def _spawn_food(self) -> None:
        """Place the regular food on a random free cell."""
        self.food = self._random_free_cell()

    def _random_free_cell(self) -> Optional[Tuple[int, int]]:
        """Pick a random cell not occupied by the snake or power-ups.

        Returns:
            A free ``(col, row)`` cell, or ``None`` when the board is full.
        """
        occupied = set(self.snake)
        for extra in (self.food, self.golden_cell):
            if extra is not None:
                occupied.add(extra)
        free_cells = [
            (col, row)
            for col in range(GRID_COLS)
            for row in range(GRID_ROWS)
            if (col, row) not in occupied
        ]
        return random.choice(free_cells) if free_cells else None

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    def queue_direction(self, new_direction: Tuple[int, int]) -> None:
        """Request a direction change for the next tick.

        Silently ignores requests that equal the current direction or would
        reverse the snake into itself (180-degree turn).

        Args:
            new_direction: One of DIR_UP / DIR_DOWN / DIR_LEFT / DIR_RIGHT.
        """
        if new_direction == self.direction:
            return
        if new_direction == OPPOSITE_DIRECTION[self.direction]:
            return
        self.next_direction = new_direction

    def toggle_pause(self) -> None:
        """Pause or resume the round (only while the snake is alive)."""
        if self.state == STATE_PLAYING:
            self.paused = not self.paused

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------
    def update(self) -> None:
        """Advance the game by one fixed tick (move the snake one cell)."""
        if self.state != STATE_PLAYING or self.paused or self.food is None:
            return
        self._expire_golden_apple()
        self._prev_snake = list(self.snake)  # snapshot for glide interpolation
        self.direction = self.next_direction
        head_x, head_y = self.snake[0]
        delta_x, delta_y = self.direction
        new_head = (head_x + delta_x, head_y + delta_y)

        # The tail tip moves away this tick unless the snake grows, so
        # touching it is only deadly when the snake is eating.
        eats_regular = new_head == self.food
        eats_golden = self.golden_cell is not None and new_head == self.golden_cell
        body = self.snake if (eats_regular or eats_golden) else self.snake[:-1]
        hit_wall = not (
            0 <= new_head[0] < GRID_COLS and 0 <= new_head[1] < GRID_ROWS
        )
        hit_self = new_head in body
        if hit_wall or hit_self:
            self._trigger_game_over()
            return

        self.snake.insert(0, new_head)
        if eats_regular:
            self._handle_eat(SCORE_PER_FOOD, new_head)
            self.food = self._random_free_cell()
            self._maybe_spawn_golden_apple()
        elif eats_golden:
            self._handle_eat(GOLDEN_APPLE_SCORE, new_head)
            self.golden_cell = None
        else:
            self.snake.pop()

    def _handle_eat(self, base_points: int, cell: Tuple[int, int]) -> None:
        """Apply scoring, combo, particles and sound for a eaten item.

        Args:
            base_points: Points before the combo multiplier.
            cell: Grid cell where the item was eaten (particle origin).
        """
        now_ms = pygame.time.get_ticks()
        if now_ms < self.combo_expire_ms:
            self.combo_count += 1
        else:
            self.combo_count = 1  # first bite just restarts the chain
        self.combo_expire_ms = now_ms + COMBO_WINDOW_MS

        self.score += base_points * self.combo_multiplier
        if self.score > self._high_score:
            self._high_score = self.score
            self._save_high_score()

        burst_color = (
            GOLDEN_BODY_COLOR if base_points >= GOLDEN_APPLE_SCORE else FOOD_BODY_COLOR
        )
        self._spawn_particles(cell, PARTICLE_COUNT_EAT, burst_color)
        sound_key = "golden" if base_points >= GOLDEN_APPLE_SCORE else "eat"
        sound = self._sounds.get(sound_key)
        if sound is not None:
            sound.play()

    def _maybe_spawn_golden_apple(self) -> None:
        """Roll the dice: possibly spawn a temporary golden apple."""
        if self.golden_cell is not None or random.random() >= GOLDEN_APPLE_CHANCE:
            return
        cell = self._random_free_cell()
        if cell is not None:
            self.golden_cell = cell
            self.golden_expire_ms = pygame.time.get_ticks() + GOLDEN_APPLE_LIFETIME_MS

    def _expire_golden_apple(self) -> None:
        """Remove the golden apple when its lifetime is over."""
        if (
            self.golden_cell is not None
            and pygame.time.get_ticks() >= self.golden_expire_ms
        ):
            self.golden_cell = None

    def _trigger_game_over(self) -> None:
        """Switch to the game-over state with particles and sound."""
        self.state = STATE_GAME_OVER
        self._spawn_particles(self.snake[0], PARTICLE_COUNT_DEATH, COLOR_GAME_OVER_TEXT)
        sound = self._sounds.get("game_over")
        if sound is not None:
            sound.play()

    # ------------------------------------------------------------------
    # Particles
    # ------------------------------------------------------------------
    def _spawn_particles(
        self, cell: Tuple[int, int], count: int, color: Tuple[int, int, int]
    ) -> None:
        """Create a radial burst of particles at a cell centre.

        Args:
            cell: Grid cell at which the burst originates.
            count: Number of particles in the burst.
            color: Base colour of the particles.
        """
        center_x, center_y = _cell_center(cell)
        for _ in range(count):
            angle = random.uniform(0.0, 2.0 * np.pi)
            speed = PARTICLE_BASE_SPEED * random.uniform(0.4, 1.6)
            self._particles.append(
                (
                    float(center_x),
                    float(center_y),
                    np.cos(angle) * speed,
                    np.sin(angle) * speed,
                    color,
                    float(PARTICLE_LIFETIME_MS),
                )
            )

    def update_effects(self, delta_ms: float) -> None:
        """Advance particle effects by ``delta_ms`` (called every frame).

        Args:
            delta_ms: Elapsed time since the previous frame in ms.
        """
        alive: List[Tuple[float, float, float, float, Tuple[int, int, int], float]] = []
        for x, y, vx, vy, color, lifetime in self._particles:
            remaining = lifetime - delta_ms
            if remaining <= 0.0:
                continue
            alive.append((x + vx * delta_ms, y + vy * delta_ms, vx, vy, color, remaining))
        self._particles = alive

    # ------------------------------------------------------------------
    # Rendering (everything on top of the camera picture)
    # ------------------------------------------------------------------
    def render(self, surface: pygame.Surface, tick_alpha: float = 1.0) -> None:
        """Draw the game overlay on top of the camera picture.

        Args:
            surface: The window surface; the camera has already been
                blitted by the caller.
            tick_alpha: 0.0 right after a game tick, 1.0 just before the
                next one; used to glide the snake smoothly between cells.
        """
        self._draw_scrim(surface)
        self._draw_grid(surface)
        self._draw_food(surface)
        self._draw_golden_apple(surface)
        self._draw_snake(surface, tick_alpha)
        self._draw_particles(surface)
        self._draw_hud(surface)
        if self.state == STATE_GAME_OVER:
            self._draw_game_over(surface)
        elif self.paused:
            self._draw_paused(surface)

    def _draw_scrim(self, surface: pygame.Surface) -> None:
        """Dim the camera picture slightly so the game stays readable."""
        scrim = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        scrim.fill(SCRIM_COLOR)
        surface.blit(scrim, (0, 0))

    def _draw_grid(self, surface: pygame.Surface) -> None:
        """Draw a faint grid over the camera so the playfield is visible."""
        grid = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        for col in range(1, GRID_COLS):
            x = col * CELL_SIZE
            pygame.draw.line(
                grid, COLOR_GRID_LINE, (x, 0), (x, WINDOW_HEIGHT)
            )
        for row in range(1, GRID_ROWS):
            y = row * CELL_SIZE
            pygame.draw.line(
                grid, COLOR_GRID_LINE, (0, y), (WINDOW_WIDTH, y)
            )
        surface.blit(grid, (0, 0))

    def _draw_apple(
        self,
        surface: pygame.Surface,
        cell: Tuple[int, int],
        body_color: Tuple[int, int, int],
        highlight_color: Tuple[int, int, int],
        pulse: bool,
    ) -> None:
        """Draw one apple (circle, highlight, stem) at a cell.

        Args:
            surface: The window surface to draw on.
            cell: Grid cell hosting the apple.
            body_color: Main apple colour.
            highlight_color: Colour of the glossy highlight dot.
            pulse: Whether the apple should gently breathe over time.
        """
        center_x, center_y = _cell_center(cell)
        radius = FOOD_RADIUS
        if pulse:
            phase = (pygame.time.get_ticks() % FOOD_PULSE_PERIOD_MS) / FOOD_PULSE_PERIOD_MS
            radius += int(round(FOOD_PULSE_AMPLITUDE * np.sin(2.0 * np.pi * phase)))
        if body_color == GOLDEN_BODY_COLOR:
            glow_color = GOLDEN_BODY_COLOR
        else:
            glow_color = FOOD_GLOW_COLOR
        _blit_glow(surface, (center_x, center_y), radius + FOOD_GLOW_EXTRA, glow_color, FOOD_GLOW_ALPHA)
        pygame.draw.circle(surface, body_color, (center_x, center_y), radius)
        pygame.draw.circle(
            surface,
            highlight_color,
            (center_x - FOOD_HIGHLIGHT_OFFSET, center_y - FOOD_HIGHLIGHT_OFFSET),
            FOOD_HIGHLIGHT_RADIUS,
        )
        stem_start = (center_x, center_y - radius + FOOD_STEM_WIDTH)
        stem_end = (
            center_x + FOOD_STEM_TILT,
            center_y - radius - FOOD_STEM_LENGTH + FOOD_STEM_WIDTH,
        )
        pygame.draw.line(
            surface, FOOD_STEM_COLOR, stem_start, stem_end, FOOD_STEM_WIDTH
        )
        pygame.draw.polygon(
            surface,
            FOOD_LEAF_COLOR,
            [
                (center_x + 1, center_y - radius + 1),
                (center_x + 9, center_y - radius - 6),
                (center_x + 5, center_y - radius + 3),
            ],
        )

    def _draw_food(self, surface: pygame.Surface) -> None:
        """Draw the regular red apple with a gentle breathing pulse."""
        if self.food is None:
            return
        self._draw_apple(surface, self.food, FOOD_BODY_COLOR, FOOD_HIGHLIGHT_COLOR, True)

    def _draw_golden_apple(self, surface: pygame.Surface) -> None:
        """Draw the golden power apple, blinking near the end of its life."""
        if self.golden_cell is None:
            return
        remaining = self.golden_expire_ms - pygame.time.get_ticks()
        blinking = remaining < GOLDEN_APPLE_BLINK_MS
        if blinking and (pygame.time.get_ticks() // (GOLDEN_APPLE_BLINK_MS // 4)) % 2 == 0:
            return
        self._draw_apple(
            surface, self.golden_cell, GOLDEN_BODY_COLOR, GOLDEN_HIGHLIGHT_COLOR, False
        )
        # Sparkle ring to make the power-up unmistakable.
        center_x, center_y = _cell_center(self.golden_cell)
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            pygame.draw.circle(
                surface,
                GOLDEN_SPARK_COLOR,
                (
                    center_x + dx * GOLDEN_SPARK_DISTANCE,
                    center_y + dy * GOLDEN_SPARK_DISTANCE,
                ),
                GOLDEN_SPARK_RADIUS,
            )

    def _draw_snake(self, surface: pygame.Surface, tick_alpha: float) -> None:
        """Draw the gliding snake: glow, tapered gradient body and head.

        The body is a tail-to-head chain of overlapping circles that taper
        towards the tail tip, each with a dark outline, alternating segment
        shading and a small top sheen. Segment positions are interpolated
        between grid ticks so movement looks fluid instead of cell-jumpy.
        """
        points = self._interpolated_centers(tick_alpha)
        _blit_glow(
            surface,
            points[0],
            SNAKE_HEAD_RADIUS + SNAKE_GLOW_EXTRA,
            SNAKE_GLOW_COLOR,
            SNAKE_GLOW_ALPHA,
        )
        count = len(points)
        dim = 1.0 if self.state == STATE_PLAYING else SNAKE_DEATH_DIM
        # Tail first so the head is drawn last and stays on top.
        for index in range(count - 1, 0, -1):
            gradient = index / max(1, count - 1)  # 0.0 near head ... 1.0 tail
            center = points[index]
            radius = int(
                SNAKE_SEGMENT_RADIUS
                + (SNAKE_TAIL_MIN_RADIUS - SNAKE_SEGMENT_RADIUS) * gradient
            )
            color = _lerp_color(SNAKE_HEAD_COLOR, SNAKE_TAIL_COLOR, gradient)
            if index % 2 == 1:
                color = _multiply_color(color, SNAKE_ALT_DARKEN)
            color = _multiply_color(color, dim)
            pygame.draw.circle(
                surface,
                SNAKE_OUTLINE_COLOR,
                center,
                radius + SNAKE_OUTLINE_EXTRA,
            )
            pygame.draw.circle(surface, color, center, radius)
            if radius >= SNAKE_SHEEN_MIN_RADIUS:
                pygame.draw.circle(
                    surface,
                    _mix_with_white(color, SNAKE_SHEEN_MIX),
                    (int(center[0] - radius * 0.22), int(center[1] - radius * 0.30)),
                    max(1, int(radius * 0.36)),
                )
        self._draw_head(surface, points)

    def _interpolated_centers(self, tick_alpha: float) -> List[Tuple[int, int]]:
        """Blend every segment between its previous and current cell.

        Segment ``i`` slides from where it was before the last tick to where
        it is now; a newly grown tail segment stays put for one tick, which
        reads visually as growth.

        Args:
            tick_alpha: 0.0 right after a tick, 1.0 just before the next.

        Returns:
            Window-coordinate pixel positions for every segment.
        """
        previous = self._prev_snake or self.snake
        points: List[Tuple[int, int]] = []
        for index, cell in enumerate(self.snake):
            old_cell = previous[index] if index < len(previous) else previous[-1]
            new_x, new_y = _cell_center(cell)
            old_x, old_y = _cell_center(old_cell)
            points.append(
                (
                    int(old_x + (new_x - old_x) * tick_alpha),
                    int(old_y + (new_y - old_y) * tick_alpha),
                )
            )
        return points

    def _draw_head(
        self, surface: pygame.Surface, points: List[Tuple[int, int]]
    ) -> None:
        """Draw the head disc plus tongue, mouth and expressive eyes.

        The look direction comes from the interpolated head/neck vector so
        the face glides through turns instead of snapping 90 degrees. The
        mouth opens as the apple gets close, the forked tongue flicks on a
        fixed period, and a dead snake gets X-shaped eyes.
        """
        head_x, head_y = points[0]
        look_x, look_y = _head_look(points, self.direction)
        side_x, side_y = -look_y, look_x  # perpendicular to travel
        radius = SNAKE_HEAD_RADIUS

        head_color = _mix_with_white(SNAKE_HEAD_COLOR, 0.10)
        if self.state != STATE_PLAYING:
            head_color = _multiply_color(head_color, SNAKE_DEATH_DIM)
        pygame.draw.circle(
            surface,
            SNAKE_OUTLINE_COLOR,
            (head_x, head_y),
            radius + SNAKE_OUTLINE_EXTRA,
        )
        pygame.draw.circle(surface, head_color, (head_x, head_y), radius)
        pygame.draw.circle(
            surface,
            _mix_with_white(head_color, 0.35),
            (int(head_x - radius * 0.22), int(head_y - radius * 0.30)),
            max(1, int(radius * 0.40)),
        )

        openness = 0.0
        if self.state == STATE_PLAYING and self.food is not None:
            food_x, food_y = _cell_center(self.food)
            distance = math.hypot(food_x - head_x, food_y - head_y)
            openness = max(
                0.0, 1.0 - distance / (MOUTH_RANGE_CELLS * CELL_SIZE)
            )
        tongue_out = 0.0
        if self.state == STATE_PLAYING:
            phase = pygame.time.get_ticks() % TONGUE_PERIOD_MS
            if phase < TONGUE_OUT_MS:
                tongue_out = math.sin(math.pi * phase / TONGUE_OUT_MS)

        if tongue_out > 0.05 and openness < 0.35:
            base = (
                head_x + look_x * radius * 0.85,
                head_y + look_y * radius * 0.85,
            )
            tip = (
                head_x + look_x * (radius * 0.85 + tongue_out * TONGUE_LENGTH),
                head_y + look_y * (radius * 0.85 + tongue_out * TONGUE_LENGTH),
            )
            pygame.draw.line(surface, TONGUE_COLOR, base, tip, TONGUE_WIDTH)
            for side in (-1, 1):
                fork_tip = (
                    tip[0] + look_x * 4 + side_x * TONGUE_FORK * side,
                    tip[1] + look_y * 4 + side_y * TONGUE_FORK * side,
                )
                pygame.draw.line(surface, TONGUE_COLOR, tip, fork_tip, 2)
        if openness > 0.12:
            jaw = radius * (0.50 + 0.55 * openness)
            pygame.draw.polygon(
                surface,
                MOUTH_COLOR,
                (
                    (head_x + side_x * jaw, head_y + side_y * jaw),
                    (
                        head_x + look_x * radius * 1.15,
                        head_y + look_y * radius * 1.15,
                    ),
                    (head_x - side_x * jaw, head_y - side_y * jaw),
                ),
            )

        for side in (-1, 1):
            eye_x = int(
                head_x
                + look_x * radius * EYE_FORWARD_RATIO
                + side_x * radius * EYE_SIDE_RATIO * side
            )
            eye_y = int(
                head_y
                + look_y * radius * EYE_FORWARD_RATIO
                + side_y * radius * EYE_SIDE_RATIO * side
            )
            if self.state != STATE_PLAYING:
                size = DEAD_EYE_SIZE
                pygame.draw.line(
                    surface,
                    DEAD_EYE_COLOR,
                    (eye_x - size, eye_y - size),
                    (eye_x + size, eye_y + size),
                    3,
                )
                pygame.draw.line(
                    surface,
                    DEAD_EYE_COLOR,
                    (eye_x - size, eye_y + size),
                    (eye_x + size, eye_y - size),
                    3,
                )
                continue
            pygame.draw.circle(
                surface, EYE_SCLERA_COLOR, (eye_x, eye_y), EYE_SCLERA_RADIUS
            )
            pupil_x = int(
                eye_x + look_x * EYE_SCLERA_RADIUS * PUPIL_FORWARD_RATIO
            )
            pupil_y = int(
                eye_y + look_y * EYE_SCLERA_RADIUS * PUPIL_FORWARD_RATIO
            )
            pygame.draw.circle(
                surface, EYE_PUPIL_COLOR, (pupil_x, pupil_y), EYE_PUPIL_RADIUS
            )
            pygame.draw.circle(
                surface,
                EYE_GLINT_COLOR,
                (pupil_x - 1, pupil_y - 1),
                EYE_GLINT_RADIUS,
            )

    def _draw_particles(self, surface: pygame.Surface) -> None:
        """Draw all living particles, fading them out over their lifetime."""
        for x, y, _vx, _vy, color, lifetime in self._particles:
            life_ratio = max(0.0, min(1.0, lifetime / PARTICLE_LIFETIME_MS))
            fade = 1.0 - life_ratio
            pygame.draw.circle(
                surface,
                _dim_color(color, fade),
                (int(x), int(y)),
                max(1, int(PARTICLE_BASE_RADIUS * life_ratio) + 1),
            )

    def _blit_text_with_shadow(
        self, surface: pygame.Surface, text: pygame.Surface, position: Tuple[int, int]
    ) -> None:
        """Blit text with a dark shadow so it reads well on the camera.

        Args:
            surface: The window surface to draw on.
            text: The pre-rendered text surface.
            position: Top-left pixel position of the text.
        """
        shadow = pygame.Surface(text.get_size(), pygame.SRCALPHA)
        shadow.fill((*COLOR_TEXT_SHADOW, 160))
        surface.blit(shadow, position)
        surface.blit(
            text,
            (position[0] + TEXT_SHADOW_OFFSET, position[1] + TEXT_SHADOW_OFFSET),
        )

    def _draw_hud(self, surface: pygame.Surface) -> None:
        """Draw score, high score, level, combo and the control hint."""
        score_text = self._font_score.render(
            f"Score: {self.score}", True, COLOR_SCORE_TEXT
        )
        hi_text = self._font_score.render(
            f"Hi: {max(self._high_score, self.score)}", True, COLOR_HI_TEXT
        )
        level_text = self._font_score.render(f"Lv {self.level}", True, COLOR_LEVEL_TEXT)
        self._blit_text_with_shadow(
            surface, score_text, (TEXT_OFFSET_X, TEXT_OFFSET_Y)
        )
        self._blit_text_with_shadow(
            surface, hi_text, (TEXT_OFFSET_X, TEXT_OFFSET_Y + TEXT_LINE_STEP_Y)
        )
        self._blit_text_with_shadow(
            surface,
            level_text,
            (
                WINDOW_WIDTH - level_text.get_width() - TEXT_OFFSET_X,
                TEXT_OFFSET_Y,
            ),
        )
        self._draw_combo_indicator(surface)
        hint_text = self._font_hint.render(
            "Finger steers  |  P pause  |  R restart  |  Q quit",
            True,
            COLOR_HINT_TEXT,
        )
        self._blit_text_with_shadow(
            surface, hint_text, (TEXT_OFFSET_X, HINT_TEXT_OFFSET_Y)
        )

    def _draw_combo_indicator(self, surface: pygame.Surface) -> None:
        """Show the active combo multiplier (dim while it is winding down)."""
        now_ms = pygame.time.get_ticks()
        active = self.combo_count > 1 and now_ms < self.combo_expire_ms
        if not active:
            return
        color = (
            COLOR_COMBO_TEXT
            if self.combo_expire_ms - now_ms > COMBO_WINDOW_MS // 3
            else COLOR_COMBO_DIM
        )
        combo_text = self._font_score.render(
            f"COMBO x{self.combo_multiplier}", True, color
        )
        self._blit_text_with_shadow(
            surface,
            combo_text,
            (TEXT_OFFSET_X, TEXT_OFFSET_Y + 2 * TEXT_LINE_STEP_Y),
        )

    def _draw_game_over(self, surface: pygame.Surface) -> None:
        """Dim the picture and show the game-over message and options."""
        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill(COLOR_OVERLAY_BLACK)
        surface.blit(overlay, (0, 0))

        center_x = WINDOW_WIDTH // 2
        title = self._font_title.render("GAME OVER", True, COLOR_GAME_OVER_TEXT)
        score_line = self._font_menu.render(
            f"Score: {self.score}   (Level {self.level})", True, COLOR_MENU_TEXT
        )
        high_line = self._font_menu.render(
            f"High score: {self._high_score}", True, COLOR_HIGHSCORE_TEXT
        )
        restart = self._font_menu.render("Press R to restart", True, COLOR_MENU_TEXT)
        quit_msg = self._font_menu.render("Press Q to quit", True, COLOR_MENU_TEXT)
        surface.blit(title, (center_x - title.get_width() // 2, GAME_OVER_TITLE_Y))
        surface.blit(
            score_line, (center_x - score_line.get_width() // 2, GAME_OVER_SCORE_Y)
        )
        surface.blit(
            high_line,
            (center_x - high_line.get_width() // 2, GAME_OVER_HIGHSCORE_Y),
        )
        surface.blit(
            restart, (center_x - restart.get_width() // 2, GAME_OVER_RESTART_Y)
        )
        surface.blit(
            quit_msg, (center_x - quit_msg.get_width() // 2, GAME_OVER_QUIT_Y)
        )

    def _draw_paused(self, surface: pygame.Surface) -> None:
        """Dim the picture and show the paused message."""
        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill(COLOR_OVERLAY_BLACK)
        surface.blit(overlay, (0, 0))
        center_x = WINDOW_WIDTH // 2
        paused = self._font_title.render("PAUSED", True, COLOR_PAUSED_TEXT)
        resume = self._font_menu.render("Press P to resume", True, COLOR_MENU_TEXT)
        surface.blit(paused, (center_x - paused.get_width() // 2, PAUSED_TEXT_Y))
        surface.blit(
            resume,
            (
                center_x - resume.get_width() // 2,
                PAUSED_TEXT_Y + GAME_OVER_RESTART_Y // 2,
            ),
        )


def _convert_frame_to_surface(frame_rgb: np.ndarray) -> pygame.Surface:
    """Convert an RGB numpy frame into a blittable Pygame surface.

    Args:
        frame_rgb: RGB frame of size WINDOW_WIDTH x WINDOW_HEIGHT.

    Returns:
        A Pygame surface sharing the frame's pixel data.
    """
    return pygame.image.frombuffer(
        frame_rgb.tobytes(), (WINDOW_WIDTH, WINDOW_HEIGHT), "RGB"
    )


def _draw_camera_placeholder(
    surface: pygame.Surface, message: str, font: pygame.font.Font
) -> None:
    """Show a message when the camera is unavailable.

    Args:
        surface: The window surface to draw on.
        message: The message to show, centred in the window.
        font: Font used to render the message.
    """
    surface.fill(COLOR_TEXT_SHADOW)
    text = font.render(message, True, COLOR_CAMERA_ERROR)
    surface.blit(
        text,
        (
            WINDOW_WIDTH // 2 - text.get_width() // 2,
            WINDOW_HEIGHT // 2 - text.get_height() // 2,
        ),
    )


def _handle_events(game: SnakeGame) -> bool:
    """Process the Pygame event queue.

    Args:
        game: The game instance that receives keyboard input.

    Returns:
        ``False`` when the application should shut down, else ``True``.
    """
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return False
        if event.type != pygame.KEYDOWN:
            continue
        if event.key == pygame.K_q:
            return False
        if event.key == pygame.K_r:
            game.reset()
        elif event.key == pygame.K_p:
            game.toggle_pause()
        elif event.key == pygame.K_UP:
            game.queue_direction(DIR_UP)
        elif event.key == pygame.K_DOWN:
            game.queue_direction(DIR_DOWN)
        elif event.key == pygame.K_LEFT:
            game.queue_direction(DIR_LEFT)
        elif event.key == pygame.K_RIGHT:
            game.queue_direction(DIR_RIGHT)
    return True


def main() -> None:
    """Create the window, camera and game objects and run the main loop.

    The camera fills the whole 640x480 window; the snake game and all text
    are rendered on top of the camera picture. MediaPipe runs every
    HAND_DETECTION_INTERVAL frames and the snake advances on the game's
    current (level-dependent) tick. On exit the camera is released and
    MediaPipe/Pygame are closed cleanly.
    """
    pygame.mixer.pre_init(AUDIO_SAMPLE_RATE, -16, 2, 512)
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption(WINDOW_TITLE)
    clock = pygame.time.Clock()
    message_font = pygame.font.Font(None, FONT_SIZE_MENU)

    game = SnakeGame()
    camera: Optional[cv2.VideoCapture] = None
    tracker: Optional[HandTracker] = None
    frame_counter = 0
    last_tick_ms = pygame.time.get_ticks()

    try:
        camera = cv2.VideoCapture(CAMERA_DEVICE_INDEX)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_REQUEST_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_REQUEST_HEIGHT)
        camera_ready = camera.isOpened()
        if not camera_ready:
            print("WARNING: no camera found - use the arrow keys to steer.")
        tracker = HandTracker()

        running = True
        while running:
            running = _handle_events(game)
            delta_ms = clock.tick(TARGET_FPS)

            if camera_ready:
                grabbed, frame = camera.read()
                if grabbed:
                    frame = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
                    frame = cv2.flip(frame, 1)  # mirror: feels natural
                    if frame_counter % HAND_DETECTION_INTERVAL == 0:
                        tracker.process(frame)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    screen.blit(_convert_frame_to_surface(frame_rgb), (0, 0))
                else:
                    _draw_camera_placeholder(
                        screen, "Camera frame lost...", message_font
                    )
            else:
                _draw_camera_placeholder(
                    screen, "No camera - arrow keys steer", message_font
                )

            draw_zone_guides(screen)
            tracker.draw_overlay(screen)

            # Zone-based steering from the last known fingertip position.
            if game.state == STATE_PLAYING and not game.paused:
                fingertip = tracker.normalized_point(LANDMARK_INDEX_TIP)
                if fingertip is not None:
                    steering = direction_from_fingertip(
                        fingertip[0], fingertip[1], game.direction
                    )
                    if steering is not None:
                        game.queue_direction(steering)

            # Game tick on the level-dependent duration, independent of the
            # camera frame rate. Particle effects run every frame.
            game.update_effects(delta_ms)
            now_ms = pygame.time.get_ticks()
            if now_ms - last_tick_ms >= game.current_tick_ms:
                last_tick_ms = now_ms
                game.update()
            if game.state == STATE_PLAYING and not game.paused:
                tick_alpha = min(
                    1.0, (now_ms - last_tick_ms) / max(1, game.current_tick_ms)
                )
            else:
                tick_alpha = 1.0

            game.render(screen, tick_alpha)
            pygame.display.flip()
            frame_counter += 1
    finally:
        if camera is not None:
            camera.release()
        if tracker is not None:
            tracker.close()
        pygame.quit()


if __name__ == "__main__":
    main()
