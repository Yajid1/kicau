"""
Hand Gesture Detector with Auto Video Playback + Audio
=======================================================
Mendeteksi gestur tangan melalui webcam secara real-time menggunakan
MediaPipe HandLandmarker (Tasks API, v0.10+).

Ketika tangan terdeteksi, program otomatis memutar video 'kicau-mania.mp4'
di jendela terpisah (OpenCV) DENGAN SUARA (sounddevice + soundfile).

Output terminal menampilkan:
  - Landmark koordinat wrist (tiap 0.5 detik)
  - Status: moving / False
  - Label: haar_face

Dependencies:
    pip install opencv-python mediapipe numpy soundfile sounddevice moviepy
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import os
import sys
import urllib.request
import threading
import tempfile

import sounddevice as sd
import soundfile as sf

from mediapipe.tasks               import python as mp_tasks
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarkerResult,
    RunningMode,
)

# ─────────────────────────────────────────────
#  KONFIGURASI
# ─────────────────────────────────────────────
VIDEO_FILE       = "kicau-mania.mp4"
AUDIO_CACHE      = "kicau-mania_audio.wav"   # cache audio hasil ekstraksi
WEBCAM_INDEX     = 0
MOVEMENT_THRESH  = 12
HAAR_FACE_LABEL  = "haar_face"
WINDOW_CAM       = "Webcam - Hand Gesture Detection"
WINDOW_VID       = "Video Player - kicau-mania"
MODEL_PATH       = "hand_landmarker.task"
MODEL_URL        = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Warna BGR
CLR_GREEN  = (0,  230,  80)
CLR_RED    = (40,  40, 220)
CLR_CYAN   = (230, 210,  10)
CLR_YELLOW = (0,  220, 220)
CLR_WHITE  = (255, 255, 255)
CLR_DARK   = (18,   18,  18)
CLR_ORANGE = (0,  140, 255)
CLR_PURPLE = (200,  60, 180)

# Koneksi 21 landmark MediaPipe
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

# ─────────────────────────────────────────────
#  DOWNLOAD MODEL JIKA BELUM ADA
# ─────────────────────────────────────────────
def ensure_model():
    if os.path.isfile(MODEL_PATH):
        print(f"[INFO] Model ditemukan: {MODEL_PATH}")
        return
    print(f"[INFO] Mengunduh model MediaPipe...\n       {MODEL_URL}")
    try:
        def hook(b, bs, tot):
            if tot > 0:
                print(f"\r       {min(b*bs,tot)/1e6:.1f}/{tot/1e6:.1f} MB", end="", flush=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=hook)
        print(f"\n[INFO] Model berhasil diunduh: {MODEL_PATH}")
    except Exception as e:
        print(f"\n[ERROR] Gagal mengunduh model: {e}")
        sys.exit(1)

# ─────────────────────────────────────────────
#  EKSTRAK AUDIO DARI VIDEO -> WAV
# ─────────────────────────────────────────────
def extract_audio(video_path: str, wav_path: str) -> bool:
    """
    Ekstrak audio dari video ke file WAV menggunakan moviepy.
    Return True jika berhasil.
    """
    if os.path.isfile(wav_path):
        print(f"[INFO] Audio cache ditemukan: {wav_path}")
        return True
    if not os.path.isfile(video_path):
        print(f"[WARNING] Video '{video_path}' tidak ditemukan, skip audio.")
        return False
    try:
        print(f"[INFO] Mengekstrak audio dari '{video_path}' -> '{wav_path}'...")
        from moviepy import VideoFileClip
        clip = VideoFileClip(video_path)
        if clip.audio is None:
            print("[WARNING] Video tidak memiliki track audio.")
            clip.close()
            return False
        clip.audio.write_audiofile(wav_path, logger=None)
        clip.close()
        print(f"[INFO] Audio berhasil diekstrak: {wav_path}")
        return True
    except Exception as e:
        print(f"[WARNING] Gagal ekstrak audio: {e}")
        return False

# ─────────────────────────────────────────────
#  STATE APLIKASI
# ─────────────────────────────────────────────
class AppState:
    hand_detected  = False
    is_moving      = False
    status_label   = "False"
    latest_result  = None
    prev_lm_list   = None
    # Video
    video_cap      = None
    video_playing  = False
    # Audio
    audio_data     = None    # numpy array audio
    audio_samplerate = 44100
    audio_thread   = None
    audio_stop_evt = threading.Event()
    audio_ready    = False
    # Misc
    last_print_t   = 0.0

state = AppState()

# ─────────────────────────────────────────────
#  MUAT AUDIO KE MEMORI (sekali saja)
# ─────────────────────────────────────────────
def load_audio_to_memory(wav_path: str):
    try:
        data, samplerate = sf.read(wav_path, dtype="float32", always_2d=True)
        state.audio_data       = data
        state.audio_samplerate = samplerate
        state.audio_ready      = True
        print(f"[INFO] Audio dimuat: {data.shape[0]/samplerate:.1f} detik @ {samplerate} Hz")
    except Exception as e:
        print(f"[WARNING] Gagal memuat audio: {e}")
        state.audio_ready = False

# ─────────────────────────────────────────────
#  AUDIO PLAYBACK THREAD
# ─────────────────────────────────────────────
def _audio_loop(stop_evt: threading.Event):
    """Thread: putar audio berulang selama stop_evt tidak di-set."""
    if not state.audio_ready or state.audio_data is None:
        return
    data       = state.audio_data
    samplerate = state.audio_samplerate
    channels   = data.shape[1]

    while not stop_evt.is_set():
        pos = 0
        n   = len(data)
        try:
            with sd.OutputStream(samplerate=samplerate, channels=channels, dtype="float32") as stream:
                chunk = 2048
                while not stop_evt.is_set() and pos < n:
                    end   = min(pos + chunk, n)
                    stream.write(data[pos:end])
                    pos   = end
        except Exception as e:
            print(f"[WARNING] Audio error: {e}")
            break
        # jika stop_evt belum di-set, loop lagi (repeat)

def start_audio():
    if not state.audio_ready:
        return
    stop_audio()                           # hentikan kalau ada
    state.audio_stop_evt = threading.Event()
    t = threading.Thread(target=_audio_loop, args=(state.audio_stop_evt,), daemon=True)
    t.start()
    state.audio_thread = t

def stop_audio():
    state.audio_stop_evt.set()
    if state.audio_thread and state.audio_thread.is_alive():
        state.audio_thread.join(timeout=1.0)
    state.audio_thread = None

# ─────────────────────────────────────────────
#  CALLBACK MediaPipe
# ─────────────────────────────────────────────
def hand_result_callback(result: HandLandmarkerResult, output_image, timestamp_ms: int):
    state.latest_result = result

# ─────────────────────────────────────────────
#  GAMBAR LANDMARK TANGAN
# ─────────────────────────────────────────────
def draw_hand_landmarks(frame, hand_landmarks_list):
    h, w = frame.shape[:2]
    for hand_lms in hand_landmarks_list:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(frame, pts[a], pts[b], CLR_GREEN, 2, cv2.LINE_AA)
        for i, (px, py) in enumerate(pts):
            color = CLR_ORANGE if i == 0 else (CLR_PURPLE if i in (4,8,12,16,20) else CLR_WHITE)
            cv2.circle(frame, (px, py), 5, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 5, CLR_DARK, 1, cv2.LINE_AA)

# ─────────────────────────────────────────────
#  HITUNG GERAKAN
# ─────────────────────────────────────────────
def compute_movement(curr_list, prev_list, img_w, img_h) -> bool:
    if prev_list is None or not curr_list or not prev_list:
        return False
    curr = curr_list[0]
    prev = prev_list[0]
    n    = min(len(curr), len(prev))
    if n == 0:
        return False
    delta = sum(
        np.hypot((curr[i].x - prev[i].x) * img_w,
                 (curr[i].y - prev[i].y) * img_h)
        for i in range(n)
    ) / n
    return delta > MOVEMENT_THRESH

# ─────────────────────────────────────────────
#  OVERLAY WEBCAM
# ─────────────────────────────────────────────
def draw_overlay(frame, hand_detected, status_label, haar_label, fps):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 115), CLR_DARK, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, "Hand Gesture Detector  |  MediaPipe + OpenCV",
                (12, 28), cv2.FONT_HERSHEY_DUPLEX, 0.70, CLR_CYAN, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, CLR_YELLOW, 2, cv2.LINE_AA)

    det_color = CLR_GREEN if hand_detected else CLR_RED
    det_text  = "Hand: DETECTED" if hand_detected else "Hand: Not Detected"
    cv2.putText(frame, det_text, (12, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, det_color, 2, cv2.LINE_AA)

    stat_color = CLR_ORANGE if status_label == "moving" else CLR_WHITE
    cv2.putText(frame, f"Status: {status_label}", (12, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, stat_color, 2, cv2.LINE_AA)

    cv2.putText(frame, f"Label: {haar_label}", (12, 107),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, CLR_YELLOW, 1, cv2.LINE_AA)

    cv2.line(frame, (0, 115), (w, 115), CLR_CYAN, 1)
    cv2.putText(frame, "Q/Esc = Quit  |  R = Reset video  |  Tangan terdeteksi -> video + audio diputar",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1, cv2.LINE_AA)

# ─────────────────────────────────────────────
#  KONTROL VIDEO (frame)
# ─────────────────────────────────────────────
def open_video():
    if not os.path.isfile(VIDEO_FILE):
        print(f"[WARNING] File video '{VIDEO_FILE}' tidak ditemukan.")
        return
    if state.video_cap is None:
        state.video_cap = cv2.VideoCapture(VIDEO_FILE)
    else:
        state.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    state.video_playing = True
    start_audio()
    print(f"[INFO] Video + audio diputar: {VIDEO_FILE}")

def close_video():
    state.video_playing = False
    stop_audio()
    if state.video_cap is not None:
        state.video_cap.release()
        state.video_cap = None
    try:
        cv2.destroyWindow(WINDOW_VID)
    except Exception:
        pass
    print("[INFO] Video + audio dihentikan.")

def tick_video():
    if not state.video_playing or state.video_cap is None:
        return False
    ret, vframe = state.video_cap.read()
    if not ret:
        state.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return True
    vh, vw = vframe.shape[:2]
    if vw > 720:
        scale  = 720 / vw
        vframe = cv2.resize(vframe, (720, int(vh * scale)))
    cv2.imshow(WINDOW_VID, vframe)
    return True

# ─────────────────────────────────────────────
#  TERMINAL OUTPUT
# ─────────────────────────────────────────────
def terminal_print(hand_detected, status_label, hand_lm_list):
    now = time.time()
    if now - state.last_print_t < 0.5:
        return
    state.last_print_t = now
    sep = "-" * 58
    print(sep)
    print(f"  [{HAAR_FACE_LABEL}]")
    print(f"  Hand Detected : {'YES' if hand_detected else 'NO'}")
    print(f"  Status        : {status_label}")
    if hand_lm_list:
        for hi, lm_list in enumerate(hand_lm_list):
            w = lm_list[0]
            print(f"  Hand #{hi+1} Wrist : x={w.x:.4f}  y={w.y:.4f}  z={w.z:.4f}")
    print(sep)

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    ensure_model()

    # Ekstrak & muat audio
    if os.path.isfile(VIDEO_FILE):
        has_audio = extract_audio(VIDEO_FILE, AUDIO_CACHE)
        if has_audio:
            load_audio_to_memory(AUDIO_CACHE)
    else:
        print(f"[WARNING] '{VIDEO_FILE}' belum ada. Taruh di folder yang sama dengan skrip.")

    print("=" * 58)
    print("  Hand Gesture Detector + Video Auto-Playback + Audio")
    print("  MediaPipe Tasks API (v0.10+) + OpenCV + sounddevice")
    print(f"  Video  : {VIDEO_FILE}")
    print(f"  Audio  : {'OK - ' + AUDIO_CACHE if state.audio_ready else 'Tidak tersedia'}")
    print(f"  Webcam : index {WEBCAM_INDEX}")
    print("  Tekan Q/Esc untuk keluar, R untuk reset video")
    print("=" * 58)

    # Inisialisasi HandLandmarker
    base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options = HandLandmarkerOptions(
        base_options=base_options,
        running_mode=RunningMode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=hand_result_callback,
    )
    landmarker = HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print("[ERROR] Tidak bisa membuka webcam!")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    prev_time = time.time()
    timestamp = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Gagal membaca frame webcam.")
            break

        frame = cv2.flip(frame, 1)
        img_h, img_w = frame.shape[:2]

        # Kirim ke MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp += 1
        landmarker.detect_async(mp_image, timestamp)

        # Baca hasil
        result       = state.latest_result
        hand_lm_list = []

        if result and result.hand_landmarks:
            hand_lm_list       = result.hand_landmarks
            state.hand_detected = True
            state.is_moving     = compute_movement(hand_lm_list, state.prev_lm_list, img_w, img_h)
            state.status_label  = "moving" if state.is_moving else "False"
            state.prev_lm_list  = hand_lm_list
            draw_hand_landmarks(frame, hand_lm_list)
        else:
            state.hand_detected = False
            state.status_label  = "False"
            state.prev_lm_list  = None

        # Kontrol video + audio
        if state.hand_detected and not state.video_playing:
            open_video()
        elif not state.hand_detected and state.video_playing:
            close_video()

        if state.video_playing:
            tick_video()

        # FPS
        cur_time  = time.time()
        fps       = 1.0 / max(cur_time - prev_time, 1e-9)
        prev_time = cur_time

        draw_overlay(frame, state.hand_detected, state.status_label, HAAR_FACE_LABEL, fps)
        terminal_print(state.hand_detected, state.status_label, hand_lm_list)
        cv2.imshow(WINDOW_CAM, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            print("[INFO] Keluar...")
            break
        if key in (ord('r'), ord('R')) and state.video_playing:
            if state.video_cap:
                state.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            stop_audio()
            start_audio()
            print("[INFO] Video + audio di-reset ke awal.")

    # Cleanup
    close_video()
    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Program selesai.")


if __name__ == "__main__":
    main()
