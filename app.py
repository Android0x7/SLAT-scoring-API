import os
import json
import tempfile
import numpy as np
import torch
import librosa
import parselmouth

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Accent Scoring API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Load Wav2Vec2 Model
# =========================
processor_emb = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model_emb = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
model_emb.to(device)
model_emb.eval()


# ============================================================
# AUDIO UTILITIES
# ============================================================

def load_audio(path, sr=16000):
    audio, _ = librosa.load(path, sr=sr)
    return audio


def trim_silence(audio):
    trimmed, _ = librosa.effects.trim(audio, top_db=25)
    return trimmed


# ============================================================
# WAV2VEC EMBEDDING
# ============================================================

def wav2vec_embedding_from_audio(audio):
    if len(audio) < 1600:
        audio = np.pad(audio, (0, 1600 - len(audio)))

    inputs = processor_emb(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model_emb(**inputs)

    hidden_states = outputs.last_hidden_state.squeeze(0)
    embedding = hidden_states.mean(dim=0).cpu().numpy()
    return embedding


# ============================================================
# WORD JSON LOADING
# ============================================================

def load_word_json(path):
    with open(path, "r") as f:
        data = json.load(f)

    if "words" not in data:
        raise ValueError("JSON must contain 'words' key")

    return data["words"]


def extract_segment(audio, start_sec, end_sec, sr=16000):
    start_sample = int(start_sec * sr)
    end_sample = int(end_sec * sr)

    start_sample = max(0, start_sample)
    end_sample = min(len(audio), end_sample)

    if end_sample <= start_sample:
        return np.zeros(int(0.1 * sr))

    return audio[start_sample:end_sample]


# ============================================================
# WORD-LEVEL PRONUNCIATION SCORING
# ============================================================

def word_level_similarity(native_wav, user_wav, native_words, user_words):
    native_audio = load_audio(native_wav)
    user_audio = load_audio(user_wav)

    results = []
    min_len = min(len(native_words), len(user_words))

    for i in range(min_len):
        n = native_words[i]
        u = user_words[i]

        native_seg = extract_segment(native_audio, n["start"], n["end"])
        user_seg = extract_segment(user_audio, u["start"], u["end"])

        emb_n = wav2vec_embedding_from_audio(native_seg)
        emb_u = wav2vec_embedding_from_audio(user_seg)

        sim = cosine_similarity([emb_n], [emb_u])[0][0]

        native_dur = n["end"] - n["start"]
        user_dur = u["end"] - u["start"]
        dur_diff = abs(native_dur - user_dur)

        results.append({
            "word": n["word"],
            "native_duration": round(native_dur, 3),
            "user_duration": round(user_dur, 3),
            "duration_diff": round(dur_diff, 3),
            "pronunciation_similarity": round(float(sim), 4)
        })

    return results


def accent_score_from_word_results(word_results):
    sims = [w["pronunciation_similarity"] for w in word_results]
    duration_diffs = [w["duration_diff"] for w in word_results]

    if len(sims) == 0:
        return 0.0, 0.0, 0.0

    pronunciation_score = float(np.mean(sims)) * 100

    timing_penalty = np.mean(duration_diffs)
    timing_score = max(0.0, 100 - (timing_penalty / 0.25) * 100)

    final_score = 0.75 * pronunciation_score + 0.25 * timing_score

    return round(final_score, 2), round(pronunciation_score, 2), round(timing_score, 2)


# ============================================================
# PROSODY / PITCH SCORING
# ============================================================

def extract_pitch_curve(wav_path, time_step=0.01, pitch_floor=75, pitch_ceiling=300):
    snd = parselmouth.Sound(wav_path)
    pitch = snd.to_pitch(time_step=time_step,
                         pitch_floor=pitch_floor,
                         pitch_ceiling=pitch_ceiling)

    pitch_values = pitch.selected_array['frequency']
    pitch_values[pitch_values == 0] = np.nan
    times = pitch.xs()

    return times, pitch_values


def normalize_pitch(pitch_values):
    valid = pitch_values[~np.isnan(pitch_values)]
    if len(valid) < 5:
        return pitch_values, 0.0, 0.0

    mean_pitch = np.mean(valid)
    std_pitch = np.std(valid) + 1e-6

    normalized = (pitch_values - mean_pitch) / std_pitch
    return normalized, float(mean_pitch), float(std_pitch)


def fill_nans(x):
    x = x.copy()
    isnan = np.isnan(x)
    if np.all(isnan):
        return np.zeros_like(x)

    x[isnan] = np.interp(
        np.flatnonzero(isnan),
        np.flatnonzero(~isnan),
        x[~isnan]
    )
    return x


def pitch_similarity(native_wav, user_wav):
    _, f0_n = extract_pitch_curve(native_wav)
    _, f0_u = extract_pitch_curve(user_wav)

    f0_n_norm, mean_n, _ = normalize_pitch(f0_n)
    f0_u_norm, mean_u, _ = normalize_pitch(f0_u)

    f0_n = fill_nans(f0_n_norm)
    f0_u = fill_nans(f0_u_norm)

    target_len = min(len(f0_n), len(f0_u))
    if target_len < 10:
        return 0.0, {}, []

    f0_n = np.interp(np.linspace(0, 1, target_len),
                     np.linspace(0, 1, len(f0_n)), f0_n)

    f0_u = np.interp(np.linspace(0, 1, target_len),
                     np.linspace(0, 1, len(f0_u)), f0_u)

    corr = np.corrcoef(f0_n, f0_u)[0, 1]
    if np.isnan(corr):
        corr = 0.0

    similarity_score = max(0.0, min(1.0, (corr + 1) / 2)) * 100

    native_var = float(np.std(f0_n))
    user_var = float(np.std(f0_u))

    feedback = []
    if user_var < native_var * 0.7:
        feedback.append("Your intonation is flatter than the native speaker.")
    if similarity_score < 60:
        feedback.append("Your pitch contour differs significantly from the native version.")

    details = {
        "native_mean_pitch_hz": round(mean_n, 2),
        "user_mean_pitch_hz": round(mean_u, 2),
        "pitch_curve_correlation": round(float(corr), 4),
        "native_variation": round(native_var, 4),
        "user_variation": round(user_var, 4)
    }

    return round(similarity_score, 2), details, feedback


# ============================================================
# API ENDPOINT
# ============================================================

@app.post("/accent-score-with-timestamps")
async def accent_score(
    native: UploadFile = File(...),
    user: UploadFile = File(...),
    native_words: UploadFile = File(...),
    user_words: UploadFile = File(...)
):
    with tempfile.TemporaryDirectory() as tmpdir:
        native_path = os.path.join(tmpdir, "native.wav")
        user_path = os.path.join(tmpdir, "user.wav")
        native_json = os.path.join(tmpdir, "native_words.json")
        user_json = os.path.join(tmpdir, "user_words.json")

        with open(native_path, "wb") as f:
            f.write(await native.read())

        with open(user_path, "wb") as f:
            f.write(await user.read())

        with open(native_json, "wb") as f:
            f.write(await native_words.read())

        with open(user_json, "wb") as f:
            f.write(await user_words.read())

        native_word_list = load_word_json(native_json)
        user_word_list = load_word_json(user_json)

        word_results = word_level_similarity(
            native_path, user_path,
            native_word_list, user_word_list
        )

        base_score, pronunciation_score, timing_score = \
            accent_score_from_word_results(word_results)

        pitch_score, pitch_details, pitch_feedback = \
            pitch_similarity(native_path, user_path)

        final_score = (
            0.60 * pronunciation_score +
            0.20 * timing_score +
            0.20 * pitch_score
        )

        weak_words = sorted(
            word_results,
            key=lambda x: x["pronunciation_similarity"]
        )[:5]

        return {
            "final_accent_score": round(final_score, 2),
            "pronunciation_score": pronunciation_score,
            "timing_score": timing_score,
            "pitch_score": pitch_score,
            "pitch_details": pitch_details,
            "pitch_feedback": pitch_feedback,
            "weak_words": weak_words,
            "word_analysis": word_results,
            "words_compared": len(word_results)
        }