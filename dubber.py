import os
import shutil
import asyncio
import subprocess
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator
import edge_tts
from pydub import AudioSegment

_whisper_model = None

def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        model_size = os.getenv("WHISPER_MODEL", "base")
        device = os.getenv("WHISPER_DEVICE", "cpu")
        compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
        _whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _whisper_model

async def generate_tts(text: str, voice: str, output_path: str):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)

def adjust_audio_speed(input_path: str, output_path: str, speed: float):
    safe_speed = min(max(speed, 1.0), 1.45)
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-filter:a", f"atempo={safe_speed:.2f}", output_path],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

def dub_video_to_hindi(input_video: str, output_video: str, voice_type: str, update_status):
    work_dir = output_video + "_temp"
    os.makedirs(work_dir, exist_ok=True)
    selected_voice = "hi-IN-SwaraNeural" if voice_type == "female" else "hi-IN-MadhurNeural"

    try:
        update_status(10, "Video se audio nikala ja raha hai...")
        extracted_wav = os.path.join(work_dir, "original.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-i", input_video, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", extracted_wav],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )

        orig_audio = AudioSegment.from_wav(extracted_wav)
        total_duration_ms = len(orig_audio)

        update_status(25, "AI video ki language sun kar text bana raha hai...")
        model = get_whisper_model()
        segments_gen, _ = model.transcribe(extracted_wav, beam_size=5)
        segments = list(segments_gen)

        if not segments:
            raise Exception("Video mein koi clear speech nahi mili.")

        update_status(45, "Hindi mein translate aur voice generate ho rahi hai...")
        translator = GoogleTranslator(source="auto", target="hi")
        final_audio = AudioSegment.silent(duration=total_duration_ms)
        last_end_ms = 0

        total_segs = len(segments)
        for idx, seg in enumerate(segments):
            raw_text = seg.text.strip()
            if not raw_text:
                continue

            progress = 45 + int(((idx + 1) / total_segs) * 40)
            update_status(progress, f"Hindi voice ban rahi hai ({idx + 1}/{total_segs})...")

            try:
                hindi_text = translator.translate(raw_text)
                if not hindi_text:
                    continue

                mp3_path = os.path.join(work_dir, f"seg_{idx}.mp3")
                asyncio.run(generate_tts(hindi_text, selected_voice, mp3_path))
                if not os.path.exists(mp3_path):
                    continue

                clip = AudioSegment.from_mp3(mp3_path)
                start_ms = int(seg.start * 1000)
                end_ms = int(seg.end * 1000)
                slot_duration = max(end_ms - start_ms, 500)

                if len(clip) > slot_duration * 1.08:
                    speed_factor = len(clip) / slot_duration
                    fast_mp3 = os.path.join(work_dir, f"seg_{idx}_fast.mp3")
                    adjust_audio_speed(mp3_path, fast_mp3, speed_factor)
                    clip = AudioSegment.from_mp3(fast_mp3)

                place_at = max(start_ms, last_end_ms)
                if place_at + len(clip) > len(final_audio):
                    final_audio += AudioSegment.silent(duration=(place_at + len(clip) - len(final_audio)) + 500)

                final_audio = final_audio.overlay(clip, position=place_at)
                last_end_ms = place_at + len(clip)
            except Exception:
                continue

        update_status(90, "Hindi audio ko video ke saath merge kiya ja raha hai...")
        merged_wav = os.path.join(work_dir, "hindi_final.wav")
        final_audio.export(merged_wav, format="wav")

        subprocess.run(
            ["ffmpeg", "-y", "-i", input_video, "-i", merged_wav, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-map", "0:v:0", "-map", "1:a:0", "-shortest", output_video],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        update_status(100, "Hindi video tayyar hai!")
    finally:
        if os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)
