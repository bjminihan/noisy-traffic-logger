
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pass-by SPL logger (Pi 5 + UMIK-1 + Camera Module 3):
- A/C/Z SPL, Fast/Slow time-weighting
- Event detection + photo capture + annotation
- JSON + WAV + daily CSV (includes 'tag' column)
- Defensive logging for init steps

Run (unbuffered recommended):
  python3 -u passby_spl_logger.py --device <INPUT_INDEX> --calfile /home/pi/cal/umik1_<serial>.txt
"""

import argparse, json, math, queue, time, uuid, os, csv, re
from datetime import datetime
from pathlib import Path
import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import bilinear, lfilter, butter, firwin2

# Camera/annotation
from picamera2 import Picamera2
from PIL import Image, ImageDraw, ImageFont

# ---------- Config ----------
SAMPLE_RATE = 48000
BLOCK_SIZE  = 1024                # ~21.3 ms
FAST_TC     = 0.125               # Fast time weighting
SLOW_TC     = 1.0                 # Slow time weighting

PREROLL_SEC  = 0.5
POSTROLL_SEC = 1.0
EVENT_MIN_RISE_DB     = 8.0       # trigger threshold above background
EVENT_SUSTAIN_SECONDS = 0.30      # rise must persist this long
EVENT_CLOSE_DROP_DB   = 3.0
BACKGROUND_WIN        = 20.0      # seconds

HPF_CUTOFF_HZ         = 50.0      # reduce wind/rumble
PHOTO_SIZE            = (1920, 1080)  # Still resolution for snapshots
OUT_DIR               = "events"
os.makedirs(OUT_DIR, exist_ok=True)

# Reference pressure
P_REF = 20e-6

# ---------- Calibration ----------
SENS_DBFS_PER_PA = -26.0   # placeholder; replaced by UMIK-1 calfile if provided

def dbfs_to_pa(x):
    scale = 10 ** (SENS_DBFS_PER_PA / 20.0)
    return x * scale

def parse_umik1_calibration(cal_path):
    """
    Parse miniDSP UMIK-1 calibration .txt to extract:
      - sensitivity_dbfs_per_pa (float)
      - frequency response points [(Hz, dB), ...]
    """
    cal_text = Path(cal_path).read_text(errors="ignore")
    m = re.search(r"Sensitivity.*?(-?\d+\.?\d*)\s*dB.*?FS/?Pa", cal_text, re.IGNORECASE)
    sens = float(m.group(1)) if m else None

    fr_points = []
    for line in cal_text.splitlines():
        parts = [p.strip() for p in re.split(r"[,\s]+", line) if p.strip()]
        if len(parts) >= 2:
            try:
                hz = float(parts[0]); db = float(parts[1])
                if 10 <= hz <= 40000 and -20 <= db <= 20:
                    fr_points.append((hz, db))
            except:
                pass
    fr_points.sort(key=lambda x: x[0])
    return sens, fr_points

def build_eq_fir_from_fr(fr_points, sr, taps=513):
    """Optional FIR EQ from calibration FR points."""
    if not fr_points:
        return np.array([1.0], dtype=np.float32)
    freqs = np.array([max(0.0, min(sr/2, f)) for f, _ in fr_points], dtype=float)
    gains_db = np.array([db for _, db in fr_points], dtype=float)
    if freqs[0] > 0:
        freqs  = np.insert(freqs, 0, 0.0)
        gains_db = np.insert(gains_db, 0, gains_db[0])
    if freqs[-1] < sr/2:
        freqs   = np.append(freqs, sr/2)
        gains_db = np.append(gains_db, gains_db[-1])
    idx = np.argsort(freqs); freqs = freqs[idx]; gains_db = gains_db[idx]
    gains_lin = 10 ** (gains_db / 20.0)
    freqs_norm = freqs / (sr/2)
    fir = firwin2(taps, freqs_norm, gains_lin).astype(np.float32)
    return fir

def convolve_fir(x, fir):
    if len(fir) <= 1: return x
    return np.convolve(x, fir, mode="same")

# ---------- Filters ----------
def design_highpass(sr, fc=HPF_CUTOFF_HZ, order=2):
    b, a = butter(order, fc/(sr/2), btype='highpass')
    return b, a

def a_weighting(sr):
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    z = np.array([0,0,0,0])
    p = np.array([-2*np.pi*f1, -2*np.pi*f1, -2*np.pi*f2, -2*np.pi*f3, -2*np.pi*f4, -2*np.pi*f4])
    k = (2*np.pi*f4)**2
    bA = np.poly(z) * k
    aA = np.poly(p)
    b, a = bilinear(bA, aA, sr)
    return b, a

def c_weighting(sr):
    f1, f4 = 20.598997, 12194.217
    z = np.array([0,0])
    p = np.array([-2*np.pi*f4, -2*np.pi*f4, -2*np.pi*f1, -2*np.pi*f1])
    k = (2*np.pi*f4)**2 / (2*np.pi*f1)**2
    bC = np.poly(z) * k
    aC = np.poly(p)
    b, a = bilinear(bC, aC, sr)
    return b, a

bHP, aHP = design_highpass(SAMPLE_RATE, HPF_CUTOFF_HZ)
bA, aA   = a_weighting(SAMPLE_RATE)
bC, aC   = c_weighting(SAMPLE_RATE)
bZ, aZ   = np.array([1.0]), np.array([1.0])  # Z-weighting (flat after conditioning)

# ---------- Utilities ----------
def rms(x): return float(np.sqrt(np.mean(np.square(x))))
def exp_avg(prev, new, tau, dt):
    alpha = dt / (tau + dt)
    return (1 - alpha) * prev + alpha * new

class RingBuffer:
    def __init__(self, seconds, sr):
        self.n = int(seconds * sr)
        self.buf = np.zeros(self.n, dtype=np.float32)
        self.idx = 0
        self.full = False
    def write(self, x):
        x = np.asarray(x, dtype=np.float32)
        m = len(x)
        end = (self.idx + m) % self.n
        if end < self.idx:
            self.buf[self.idx:] = x[:self.n - self.idx]
            self.buf[:end]      = x[self.n - self.idx:]
        else:
            self.buf[self.idx:end] = x
        self.idx = end
        if m >= self.n: self.full = True
    def read_all(self):
        if not self.full:
            return self.buf[:self.idx]
        return np.concatenate([self.buf[self.idx:], self.buf[:self.idx]])

# ---------- CSV summary ----------
SUMMARY_FIELDS = [
    "timestamp_local","event_id","wav","photo","photo_annotated","sample_rate",
    "LAeq_event_dB","LCeq_event_dB","LZeq_event_dB",
    "LAmax_fast_dB","LCmax_fast_dB","LZmax_fast_dB",
    "A_fast_peak_dB","A_slow_at_peak_dB",
    "C_fast_peak_dB","C_slow_at_peak_dB",
    "Z_fast_peak_dB","Z_slow_at_peak_dB",
    "background_A_fast_dB",
    "tag"  # NEW: tag column for dashboard
]

def write_summary_row(meta):
    day = meta["timestamp_local"][:8]
    csv_path = Path(OUT_DIR) / f"summary_{day}.csv"
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        if new_file: w.writeheader()
        meta.setdefault("tag", "")
        row = {k: meta.get(k, "") for k in SUMMARY_FIELDS}
        w.writerow(row)

# ---------- Camera helpers ----------
def init_camera(still_size=PHOTO_SIZE):
    picam = Picamera2()
    config = picam.create_still_configuration(main={"size": still_size})
    picam.configure(config)
    picam.start()
    return picam

def capture_snapshot(picam, path):
    picam.capture_file(path)

def annotate_image(photo_path, meta):
    img = Image.open(photo_path).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    W, H = img.size
    banner_h = int(H * 0.16)
    draw.rectangle([(0, H - banner_h), (W, H)], fill=(0, 0, 0, 160))
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    try:
        font = ImageFont.truetype(font_path, size=int(banner_h/3.4))
    except:
        font = ImageFont.load_default()
    lines = [
        f"{meta['timestamp_local']}",
        f"LAeq {meta['LAeq_event_dB']} dB | LAmax {meta['LAmax_fast_dB']} dB | BG {meta['background_A_fast_dB']} dB",
        f"A_fast {meta['A_fast_peak_dB']} | A_slow {meta['A_slow_at_peak_dB']}  "
        f"C_fast {meta['C_fast_peak_dB']} | C_slow {meta['C_slow_at_peak_dB']}  "
        f"Z_fast {meta['Z_fast_peak_dB']} | Z_slow {meta['Z_slow_at_peak_dB']}",
        (f"Tag: {meta.get('tag','')}" if meta.get('tag') else "Tag: (none)")
    ]
    x = 24
    y = H - banner_h + 10
    for line in lines:
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255))
        y += int(banner_h/3.3) + 4
    annotated_path = photo_path.replace(".jpg", "_annotated.jpg")
    img.save(annotated_path, quality=92)
    return annotated_path

# ---------- Main ----------
def run(device=None, calfile="", sens_trim_db=0.0):
    print("[init] Starting logger…")
    print(f"[init] calfile={calfile!r}, device={device!r}")

    q = queue.Queue()
    pre_audio = RingBuffer(PREROLL_SEC, SAMPLE_RATE)

    # Parse calibration & optional EQ
    eq_fir = np.array([1.0], dtype=np.float32)
    global SENS_DBFS_PER_PA
    if calfile:
        try:
            sens_db, fr_points = parse_umik1_calibration(calfile)
            if sens_db is not None:
                SENS_DBFS_PER_PA = sens_db + sens_trim_db
                print(f"[cal] Using sensitivity {SENS_DBFS_PER_PA:.2f} dBFS/Pa")
            else:
                print("[cal] Sensitivity not found in file; using default.")
            if fr_points:
                eq_fir = build_eq_fir_from_fr(fr_points, SAMPLE_RATE, taps=513)
                print(f"[cal] Built EQ FIR ({len(eq_fir)} taps).")
        except Exception as ex:
            print(f"[cal] Failed reading calfile: {ex}")
    else:
        print("[cal] No calibration file provided; using default sensitivity.")

    # Init camera
    print("[init] Initializing camera…")
    picam = init_camera(PHOTO_SIZE)
    print("[init] Camera started.")

    # Peak trackers
    fast = {"A":0.0, "C":0.0, "Z":0.0}
    slow = {"A":0.0, "C":0.0, "Z":0.0}
    peak = {"A_fast_db": -np.inf, "A_slow_db": -np.inf,
            "C_fast_db": -np.inf, "C_slow_db": -np.inf,
            "Z_fast_db": -np.inf, "Z_slow_db": -np.inf}
    bg_trace = []

    in_event = False
    rise_started_t = None
    post_hold_samples = int(POSTROLL_SEC * SAMPLE_RATE)
    post_counter = 0
    captured_audio = []
    photo_path_for_event = None

    def audio_cb(indata, frames, time_info, status):
        if status:
            print("[audio] Status:", status)
        q.put(indata.copy())

    print("[init] Opening audio stream…")
    try:
        stream = sd.InputStream(
            device=device, channels=1, samplerate=SAMPLE_RATE,
            dtype="float32", callback=audio_cb  # leave blocksize to PortAudio
        )
        stream.start()
    except Exception as ex:
        print(f"[audio] Failed to open input stream: {ex}")
        print("[audio] Retrying with default device…")
        stream = sd.InputStream(channels=1, samplerate=SAMPLE_RATE, dtype="float32", callback=audio_cb)
        stream.start()

    print("Capturing… Ctrl+C to stop.")
    try:
        while True:
            block = q.get()[:,0]
            pre_audio.write(block)

            # Conditioning: HPF + optional mic EQ
            hp    = lfilter(bHP, aHP, block)
            hp_eq = convolve_fir(hp, eq_fir)

            # Weightings
            Aw = lfilter(bA, aA, hp_eq)
            Cw = lfilter(bC, aC, hp_eq)
            Zw = hp_eq

            # Pascals
            Aw_pa = dbfs_to_pa(Aw)
            Cw_pa = dbfs_to_pa(Cw)
            Zw_pa = dbfs_to_pa(Zw)

            dt = len(block)/SAMPLE_RATE
            rA, rC, rZ = rms(Aw_pa), rms(Cw_pa), rms(Zw_pa)

            # Fast/Slow exponential averaging
            fast["A"] = exp_avg(fast["A"], rA, FAST_TC, dt)
            fast["C"] = exp_avg(fast["C"], rC, FAST_TC, dt)
            fast["Z"] = exp_avg(fast["Z"], rZ, FAST_TC, dt)

            slow["A"] = exp_avg(slow["A"], rA, SLOW_TC, dt)
            slow["C"] = exp_avg(slow["C"], rC, SLOW_TC, dt)
            slow["Z"] = exp_avg(slow["Z"], rZ, SLOW_TC, dt)

            # Convert to dB
            LA_fast = 20*np.log10((fast["A"]/P_REF) + 1e-20)
            LA_slow = 20*np.log10((slow["A"]/P_REF) + 1e-20)
            LC_fast = 20*np.log10((fast["C"]/P_REF) + 1e-20)
            LC_slow = 20*np.log10((slow["C"]/P_REF) + 1e-20)
            LZ_fast = 20*np.log10((fast["Z"]/P_REF) + 1e-20)
            LZ_slow = 20*np.log10((slow["Z"]/P_REF) + 1e-20)

            # Track peak snapshots based on A-fast
            if LA_fast > peak["A_fast_db"]:
                peak.update({
                    "A_fast_db": LA_fast, "A_slow_db": LA_slow,
                    "C_fast_db": LC_fast, "C_slow_db": LC_slow,
                    "Z_fast_db": LZ_fast, "Z_slow_db": LZ_slow
                })
                # Optional: take a single near-peak photo if none yet
                if in_event and photo_path_for_event is None:
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    uid = uuid.uuid4().hex[:8]
                    candidate_photo = os.path.join(OUT_DIR, f"car_{ts}_{uid}.jpg")
                    try:
                        capture_snapshot(picam, candidate_photo)
                        photo_path_for_event = candidate_photo
                    except Exception as e:
                        print("[cam] Photo capture failed at peak:", e)

            # Background estimate (A-fast)
            bg_trace.append(LA_fast)
            max_len = int(BACKGROUND_WIN / dt)
            if len(bg_trace) > max_len:
                bg_trace = bg_trace[-max_len:]
            bg = np.mean(bg_trace) if bg_trace else LA_fast

            # Event detection
            if LA_fast >= bg + EVENT_MIN_RISE_DB:
                if rise_started_t is None:
                    rise_started_t = time.time()
                elif (time.time() - rise_started_t) >= EVENT_SUSTAIN_SECONDS and not in_event:
                    in_event = True
                    post_counter = 0
                    captured_audio = [pre_audio.read_all()]
                    photo_path_for_event = None
                    peak = {k:(-np.inf) for k in peak.keys()}  # reset per event
                if in_event:
                    captured_audio.append(block)
            else:
                rise_started_t = None
                if in_event:
                    if LA_fast <= bg + EVENT_CLOSE_DROP_DB:
                        post_counter += len(block)
                        captured_audio.append(block)
                        if post_counter >= post_hold_samples:
                            finalize_event(
                                np.concatenate(captured_audio), bg, peak, eq_fir,
                                picam, photo_path_for_event
                            )
                            in_event = False
                            captured_audio = []
                            post_counter = 0
                            photo_path_for_event = None
                    else:
                        captured_audio.append(block)

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        try:
            stream.stop(); stream.close()
        except:
            pass

def finalize_event(audio_mono, bg_A_fast, peak, eq_fir, picam, photo_path_for_event):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:8]
    event_id = f"{ts}_{uid}"
    wav_path = os.path.join(OUT_DIR, f"car_{event_id}.wav")
    sf.write(wav_path, audio_mono, SAMPLE_RATE)

    # Capture a photo if none was taken near-peak
    if photo_path_for_event is None:
        photo_path_for_event = os.path.join(OUT_DIR, f"car_{event_id}.jpg")
        try:
            capture_snapshot(picam, photo_path_for_event)
        except Exception as e:
            print("[cam] Photo capture failed at finalize:", e)
            photo_path_for_event = ""

    # Recompute LAeq/LCeq/LZeq over the event with same conditioning
    hp    = lfilter(bHP, aHP, audio_mono)
    hp_eq = convolve_fir(hp, eq_fir)

    Aw  = lfilter(bA, aA, hp_eq)
    Cw  = lfilter(bC, aC, hp_eq)
    Zw  = hp_eq

    Aw_pa = dbfs_to_pa(Aw)
    Cw_pa = dbfs_to_pa(Cw)
    Zw_pa = dbfs_to_pa(Zw)

    def L_eq(pa):  return 20*np.log10((rms(pa)/P_REF) + 1e-20)
    def L_max(pa): return 20*np.log10((np.max(np.abs(pa))/P_REF) + 1e-20)

    meta = {
        "timestamp_local": ts,
        "event_id": event_id,
        "wav": wav_path,
        "photo": photo_path_for_event or "",
        "sample_rate": SAMPLE_RATE,
        "LAeq_event_dB": round(float(L_eq(Aw_pa)), 2),
        "LCeq_event_dB": round(float(L_eq(Cw_pa)), 2),
        "LZeq_event_dB": round(float(L_eq(Zw_pa)), 2),
        "LAmax_fast_dB": round(float(L_max(Aw_pa)), 2),
        "LCmax_fast_dB": round(float(L_max(Cw_pa)), 2),
        "LZmax_fast_dB": round(float(L_max(Zw_pa)), 2),
        "A_fast_peak_dB": round(float(peak["A_fast_db"]), 2),
        "A_slow_at_peak_dB": round(float(peak["A_slow_db"]), 2),
        "C_fast_peak_dB": round(float(peak["C_fast_db"]), 2),
        "C_slow_at_peak_dB": round(float(peak["C_slow_db"]), 2),
        "Z_fast_peak_dB": round(float(peak["Z_fast_db"]), 2),
        "Z_slow_at_peak_dB": round(float(peak["Z_slow_db"]), 2),
        "background_A_fast_dB": round(float(bg_A_fast), 2),
        "tag": ""  # default tag
    }

    # Annotate image (if captured)
    annotated_path = ""
    try:
        if meta["photo"]:
            annotated_path = annotate_image(meta["photo"], meta)
            meta["photo_annotated"] = annotated_path
        else:
            meta["photo_annotated"] = ""
    except Exception as e:
        print("[annot] Annotation failed:", e)
        meta["photo_annotated"] = ""

    # Save JSON + append to daily CSV
    json_path = os.path.join(OUT_DIR, f"car_{event_id}.json")
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2)
    write_summary_row(meta)
    print("Saved event:", json_path)

# ---------- Entry point ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=None,
                        help="Input device index from sounddevice.query_devices()")
    parser.add_argument("--calfile", type=str, default="",
                        help="Path to UMIK-1 calibration .txt")
    parser.add_argument("--sens_trim_db", type=float, default=0.0,
                        help="Optional dB trim from 94 dB calibrator check (positive raises readings)")
    args = parser.parse_args()
    run(device=args.device, calfile=args.calfile, sens_trim_db=args.sens_trim_db)
