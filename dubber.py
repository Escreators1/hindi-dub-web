import os
import re
import time
import wave
import shutil
import asyncio
import urllib.parse
import subprocess
import requests
import numpy as np
from faster_whisper import WhisperModel
import edge_tts
from gtts import gTTS

_whisper_model = None
SAMPLE_RATE = 44100


def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        model_size = os.getenv("WHISPER_MODEL", "base")
        device = os.getenv("WHISPER_DEVICE", "cpu")
        compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
        _whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _whisper_model


class MultiHindiTranslator:
    """Cloud IP par rate-limit se bachne ke liye 4 free translation engines ka automatic fallback."""

    def __init__(self, source_lang: str = "en"):
        self.source_lang = (source_lang or "en").split("-")[0].lower()
        self.disabled = set()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

    def translate(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        # Agar video pehle se Hindi mein ho toh direct return karein
        if self.source_lang == "hi":
            return text

        providers = [
            ("google_gtx", self._google_gtx),
            ("google_clients5", self._google_clients5),
            ("mymemory", self._mymemory),
            ("lingva", self._lingva),
        ]

        last_err = None
        for name, fn in providers:
            if name in self.disabled:
                continue
            try:
                res = fn(text)
                if res and res.strip():
                    return res.strip()
            except Exception as e:
                last_err = f"{name}: {e}"
                print(f"[DEBUG] Translator '{name}' fail hua, agla try kar rahe hain -> {e}", flush=True)
                if "429" in str(e) or "TooMany" in str(e) or "limit" in str(e).lower():
                    self.disabled.add(name)

        raise Exception(f"Sabhi translator fail ho gaye ({last_err})")

    def _google_gtx(self, text: str) -> str:
        r = self.session.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": self.source_lang, "tl": "hi", "dt": "t", "q": text},
            timeout=10,
        )
        if r.status_code == 429:
            raise Exception("429 Too Many Requests")
        r.raise_for_status()
        data = r.json()
        return "".join(part[0] for part in data[0] if part and part[0])

    def _google_clients5(self, text: str) -> str:
        r = self.session.get(
            "https://clients5.google.com/translate_a/t",
            params={"client": "dict-chrome-ex", "sl": self.source_lang, "tl": "hi", "q": text},
            timeout=10,
        )
        if r.status_code == 429:
            raise Exception("429 Too Many Requests")
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list) and data:
            first = data[0]
            if isinstance(first, list) and first:
                return str(first[0])
            if isinstance(first, str):
                return first
        return ""

    def _mymemory(self, text: str) -> str:
        src = self.source_lang if self.source_lang and self.source_lang != "auto" else "en"
        r = self.session.get(
            "https://api.mymemory.translated.net/get",
            params={"q": text[:490], "langpair": f"{src}|hi"},
            timeout=10,
        )
        if r.status_code == 429:
            raise Exception("429 Too Many Requests")
        r.raise_for_status()
        data = r.json()
        translated = data.get("responseData", {}).get("translatedText", "")
        if "MYMEMORY WARNING" in translated.upper():
            raise Exception("MyMemory daily limit reached")
        return translated

    def _lingva(self, text: str) -> str:
        encoded = urllib.parse.quote(text, safe="")
        src = self.source_lang or "auto"
        r = self.session.get(f"https://lingva.ml/api/v1/{src}/hi/{encoded}", timeout=10)
        r.raise_for_status()
        return r.json().get("translation", "")


async def generate_edge_tts(text: str, voice: str, output_path: str):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)


def convert_to_wav(input_path: str, output_wav: str, rate: int = SAMPLE_RATE, speed: float = 1.0):
    cmd = ["ffmpeg", "-y", "-i", input_path]
    if speed > 1.0:
        safe_speed = min(max(speed, 1.0), 1.45)
        cmd += ["-filter:a", f"atempo={safe_speed:.2f}"]
    cmd += ["-acodec", "pcm_s16le", "-ar", str(rate), "-ac", "1", output_wav]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def read_wav_float(wav_path: str):
    with wave.open(wav_path, "rb") as wf:
        nframes = wf.getnframes()
        framerate = wf.getframerate()
        raw = wf.readframes(nframes)
    if not raw:
        return np.array([], dtype=np.float32), framerate
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, framerate


def clean_text_for_tts(text: str) -> str:
    text = re.sub(r"[\[\(].*?[\]\)]", " ", text)
    text = re.sub(r"[♪♫🎵🎶*#_~]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def make_hindi_clip_wav(hindi_text: str, voice: str, work_dir: str, idx: int, use_edge: bool):
    mp3_path = os.path.join(work_dir, f"seg_{idx}.mp3")
    wav_path = os.path.join(work_dir, f"seg_{idx}.wav")

    if use_edge:
        try:
            asyncio.run(generate_edge_tts(hindi_text, voice, mp3_path))
            if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 300:
                convert_to_wav(mp3_path, wav_path, rate=SAMPLE_RATE)
                samples, _ = read_wav_float(wav_path)
                if samples.size > 0 and float(np.max(np.abs(samples))) > 0.01:
                    return mp3_path, wav_path, samples, "edge-tts", True
        except Exception as e:
            print(f"[DEBUG] edge-tts fail hua (gTTS par switch): {e}", flush=True)
            use_edge = False

    try:
        if os.path.exists(mp3_path):
            os.remove(mp3_path)
        gTTS(text=hindi_text, lang="hi", slow=False).save(mp3_path)
        if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 300:
            convert_to_wav(mp3_path, wav_path, rate=SAMPLE_RATE)
            samples, _ = read_wav_float(wav_path)
            if samples.size > 0 and float(np.max(np.abs(samples))) > 0.01:
                return mp3_path, wav_path, samples, "gTTS", use_edge
    except Exception as e:
        print(f"[DEBUG] gTTS bhi fail hua segment {idx} par: {e}", flush=True)

    return None, None, None, None, use_edge


def dub_video_to_hindi(input_video: str, output_video: str, voice_type: str, keep_bg: bool, update_status):
    work_dir = output_video + "_temp"
    os.makedirs(work_dir, exist_ok=True)
    selected_voice = "hi-IN-SwaraNeural" if voice_type == "female" else "hi-IN-MadhurNeural"

    try:
        update_status(10, "Video se audio nikala ja raha hai...")
        wav_16k = os.path.join(work_dir, "original_16k.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", input_video, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav_16k],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )

        audio_16k, _ = read_wav_float(wav_16k)
        total_duration_sec = len(audio_16k) / 16000.0
        if total_duration_sec <= 0.1:
            raise Exception("Original video mein koi audio track nahi mila.")

        update_status(25, "AI video ki language sun kar text bana raha hai...")
        model = get_whisper_model()
        segments_gen, info = model.transcribe(audio_16k, beam_size=5)
        segments = list(segments_gen)

        detected_lang = getattr(info, "language", "en") or "en"
        print(f"[DEBUG] Detected language: {detected_lang}, Segments found: {len(segments)}", flush=True)
        if not segments:
            raise Exception("Video mein koi clear speech nahi mili (sirf music ya silence hai).")

        update_status(45, "Hindi mein translate aur voice generate ho rahi hai...")
        translator = MultiHindiTranslator(source_lang=detected_lang)

        total_samples = int(total_duration_sec * SAMPLE_RATE)
        hindi_buf = np.zeros(total_samples, dtype=np.float32)
        speech_mask = np.zeros(total_samples, dtype=bool)
        last_end_idx = 0
        generated_clips = 0
        use_edge = True
        engines_used = set()

        total_segs = len(segments)
        for idx, seg in enumerate(segments):
            raw_text = clean_text_for_tts(seg.text)
            if not raw_text:
                continue

            progress = 45 + int(((idx + 1) / total_segs) * 40)
            update_status(progress, f"Hindi voice ban rahi hai ({idx + 1}/{total_segs})...")

            try:
                hindi_text = translator.translate(raw_text)
                hindi_text = clean_text_for_tts(hindi_text or "")
                if not hindi_text:
                    continue

                mp3_path, wav_path, clip, engine, use_edge = make_hindi_clip_wav(
                    hindi_text, selected_voice, work_dir, idx, use_edge
                )
                if clip is None:
                    continue

                engines_used.add(engine)
                clip_ms = int((len(clip) / SAMPLE_RATE) * 1000)
                slot_ms = max(int((seg.end - seg.start) * 1000), 500)

                if clip_ms > slot_ms * 1.10:
                    speed_factor = clip_ms / slot_ms
                    fast_wav = os.path.join(work_dir, f"seg_{idx}_fast.wav")
                    convert_to_wav(mp3_path, fast_wav, rate=SAMPLE_RATE, speed=speed_factor)
                    fast_clip, _ = read_wav_float(fast_wav)
                    if fast_clip.size > 0:
                        clip = fast_clip

                peak = float(np.max(np.abs(clip)))
                if peak > 0:
                    clip = (clip / peak) * 0.90

                start_idx = int(seg.start * SAMPLE_RATE)
                place_idx = max(start_idx, last_end_idx)
                needed = place_idx + len(clip)

                if needed > len(hindi_buf):
                    pad_len = needed - len(hindi_buf)
                    hindi_buf = np.pad(hindi_buf, (0, pad_len))
                    speech_mask = np.pad(speech_mask, (0, pad_len), constant_values=False)

                hindi_buf[place_idx:needed] = clip
                speech_mask[place_idx:needed] = True
                last_end_idx = needed
                generated_clips += 1

                print(f"[DEBUG] Seg {idx+1} ({engine}): '{raw_text[:40]}' -> '{hindi_text[:40]}'", flush=True)
                time.sleep(0.15)
            except Exception as seg_err:
                print(f"[DEBUG] Segment {idx+1} error: {seg_err}", flush=True)
                continue

        if generated_clips == 0 or float(np.max(np.abs(hindi_buf))) < 0.01:
            raise Exception("Hindi voice generate nahi ho saki. Terminal logs check karein.")

        if keep_bg:
            bg_wav = os.path.join(work_dir, "original_44k.wav")
            subprocess.run(
                ["ffmpeg", "-y", "-i", input_video, "-vn", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", bg_wav],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            bg_samples, _ = read_wav_float(bg_wav)
            if len(bg_samples) < len(hindi_buf):
                bg_samples = np.pad(bg_samples, (0, len(hindi_buf) - len(bg_samples)))
            else:
                bg_samples = bg_samples[:len(hindi_buf)]

            bg_gain = np.where(speech_mask, 0.12, 0.50).astype(np.float32)
            final_buf = np.clip(hindi_buf + (bg_samples * bg_gain), -0.98, 0.98)
        else:
            final_buf = np.clip(hindi_buf, -0.98, 0.98)

        update_status(90, "Hindi audio ko video ke saath merge kiya ja raha hai...")
        merged_wav = os.path.join(work_dir, "hindi_final.wav")
        pcm_int16 = (final_buf * 32767.0).astype(np.int16)
        with wave.open(merged_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm_int16.tobytes())

        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", input_video,
                "-i", merged_wav,
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-ar", "44100",
                "-ac", "2",
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-movflags", "+faststart",
                "-shortest",
                output_video,
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )

        engine_str = ", ".join(sorted(engines_used))
        update_status(100, f"Hindi video tayyar hai! ({generated_clips} lines dub hui - {engine_str})")
    finally:
        if os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)
