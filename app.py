from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import torch
import librosa
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model, Wav2Vec2ForCTC
from sklearn.metrics.pairwise import cosine_similarity
import tempfile
import os
import json
from typing import List, Dict


app = FastAPI(title="Accent Scoring API (Wav2Vec2 + GOP-like + Prosody)")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Embedding model
processor_emb = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model_emb = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(device)
model_emb.eval()

# CTC model for GOP-like scoring
processor_ctc = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-large-960h-lv60-self")
model_ctc = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-large-960h-lv60-self").to(device)
model_ctc.eval()


def load_audio(path, target_sr=16000):
    audio, sr = librosa.load(path, sr=target_sr)
    return audio


def trim_silence(audio, top_db=25):
    yt, _ = librosa.effects.trim(audio, top_db=top_db)
    return yt


def wav2vec_embedding(wav_path):
    audio = load_audio(wav_path)
    audio = trim_silence(audio)

    inputs = processor_emb(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model_emb(**inputs)

    hidden_states = outputs.last_hidden_state.squeeze(0)
    embedding = hidden_states.mean(dim=0).cpu().numpy()
    return embedding


def embedding_similarity(native_path, user_path):
    emb_native = wav2vec_embedding(native_path)
    emb_user = wav2vec_embedding(user_path)
    score = cosine_similarity([emb_native], [emb_user])[0][0]
    return float(score)


def gop_like_score(wav_path):
    """
    GOP-like score using wav2vec2 CTC log-probs.
    Higher means more confident phoneme/character predictions.
    """
    audio = load_audio(wav_path)
    audio = trim_silence(audio)

    inputs = processor_ctc(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        logits = model_ctc(input_values).logits  # [1, T, V]

    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)[0].cpu().numpy()  # [T, V]

    best_scores = np.max(log_probs, axis=1)
    second_best_scores = np.partition(log_probs, -2, axis=1)[:, -2]

    gop_scores = best_scores - second_best_scores
    return float(np.mean(gop_scores)), float(np.std(gop_scores))


def pitch_features(wav_path):
    """
    Extract pitch mean + pitch range.
    """
    audio = load_audio(wav_path)
    audio = trim_silence(audio)

    f0 = librosa.yin(audio, fmin=75, fmax=500, sr=16000)

    # Remove unvoiced
    f0 = f0[np.isfinite(f0)]
    if len(f0) == 0:
        return 0.0, 0.0

    mean_f0 = float(np.mean(f0))
    range_f0 = float(np.max(f0) - np.min(f0))
    return mean_f0, range_f0


def rhythm_features(wav_path):
    audio = load_audio(wav_path)
    audio = trim_silence(audio)

    duration = len(audio) / 16000.0

    onset_env = librosa.onset.onset_strength(y=audio, sr=16000)

    peaks = librosa.util.peak_pick(
        onset_env,
        pre_max=3,
        post_max=3,
        pre_avg=3,
        post_avg=3,
        delta=0.5,
        wait=5
    )

    speech_rate_proxy = len(peaks) / max(duration, 0.01)
    return float(duration), float(speech_rate_proxy)



def normalize_diff(native_val, user_val):
    if native_val == 0:
        return 1.0 if user_val != 0 else 0.0
    return abs(native_val - user_val) / abs(native_val)


def accent_score_engine(native_path, user_path):
    # 1. Embedding similarity
    emb_sim = embedding_similarity(native_path, user_path)

    # 2. GOP-like confidence comparison
    native_gop_mean, native_gop_std = gop_like_score(native_path)
    user_gop_mean, user_gop_std = gop_like_score(user_path)

    # 3. Pitch comparison
    native_mean_f0, native_range_f0 = pitch_features(native_path)
    user_mean_f0, user_range_f0 = pitch_features(user_path)

    # 4. Rhythm comparison
    native_duration, native_rate = rhythm_features(native_path)
    user_duration, user_rate = rhythm_features(user_path)

    # Differences
    pitch_mean_diff = normalize_diff(native_mean_f0, user_mean_f0)
    pitch_range_diff = normalize_diff(native_range_f0, user_range_f0)
    duration_diff = normalize_diff(native_duration, user_duration)
    rate_diff = normalize_diff(native_rate, user_rate)

    # Convert embedding similarity (0..1) into 0..100
    emb_score = emb_sim * 100

    # Convert GOP mean to a score (scale it roughly)
    # Typical GOP-like values may be around 0.2–1.5 depending on audio quality
    gop_ratio = user_gop_mean / max(native_gop_mean, 1e-6)
    gop_score = min(100, max(0, gop_ratio * 100))

    # Pitch/rhythm score: penalize large differences
    pitch_score = max(0, 100 - (pitch_mean_diff * 50 + pitch_range_diff * 50))
    rhythm_score = max(0, 100 - (duration_diff * 50 + rate_diff * 50))

    # Weighted final accent score
    final_score = (
        0.45 * emb_score +
        0.30 * gop_score +
        0.15 * pitch_score +
        0.10 * rhythm_score
    )

    final_score = float(round(final_score, 2))

    # Feedback rules
    feedback = []

    if emb_sim < 0.85:
        feedback.append("Pronunciation is noticeably different from the native sample. Try matching articulation more closely.")

    if gop_ratio < 0.85:
        feedback.append("Some phonemes are unclear or inconsistent. Speak slightly slower and more sharply.")

    if pitch_range_diff > 0.35:
        feedback.append("Your intonation pattern differs. Try using more natural pitch variation like the native speaker.")

    if rate_diff > 0.30:
        feedback.append("Your rhythm/speaking pace differs. Try matching the native speaker’s timing.")

    if final_score > 90:
        feedback.append("Excellent! Your speech is very close to the native reference.")

    return {
        "final_accent_score": final_score,

        "embedding_similarity": round(emb_sim, 4),
        "embedding_score": round(emb_score, 2),

        "native_gop_mean": round(native_gop_mean, 4),
        "user_gop_mean": round(user_gop_mean, 4),
        "gop_score": round(gop_score, 2),

        "native_pitch_mean": round(native_mean_f0, 2),
        "user_pitch_mean": round(user_mean_f0, 2),
        "native_pitch_range": round(native_range_f0, 2),
        "user_pitch_range": round(user_range_f0, 2),
        "pitch_score": round(pitch_score, 2),

        "native_duration": round(native_duration, 2),
        "user_duration": round(user_duration, 2),
        "native_rate_proxy": round(native_rate, 2),
        "user_rate_proxy": round(user_rate, 2),
        "rhythm_score": round(rhythm_score, 2),

        "feedback": feedback
    }

@app.post("/accent-score-with-timestamps")
async def accent_score_with_timestamps(
    native: UploadFile = File(...),
    user: UploadFile = File(...),
    native_words: UploadFile = File(...),
    user_words: UploadFile = File(...)
):
    with tempfile.TemporaryDirectory() as tmpdir:
        native_path = os.path.join(tmpdir, "native.wav")
        user_path = os.path.join(tmpdir, "user.wav")
        native_json_path = os.path.join(tmpdir, "native_words.json")
        user_json_path = os.path.join(tmpdir, "user_words.json")

        with open(native_path, "wb") as f:
            f.write(await native.read())

        with open(user_path, "wb") as f:
            f.write(await user.read())

        with open(native_json_path, "wb") as f:
            f.write(await native_words.read())

        with open(user_json_path, "wb") as f:
            f.write(await user_words.read())

        native_word_list = load_word_json(native_json_path)
        user_word_list = load_word_json(user_json_path)

        word_results = word_level_similarity(
            native_path, user_path, native_word_list, user_word_list
        )

        final_score, pronunciation_score, timing_score = accent_score_from_word_results(word_results)

        # find weak words
        weak_words = sorted(word_results, key=lambda x: x["pronunciation_similarity"])[:5]

        return {
            "final_accent_score": final_score,
            "pronunciation_score": pronunciation_score,
            "timing_score": timing_score,
            "weak_words": weak_words,
            "word_analysis": word_results,
            "words_compared": len(word_results)
        }


@app.get("/")
def home():
    return {"message": "Accent Scoring API is running"}


@app.post("/accent-score")
async def accent_score(native: UploadFile = File(...), user: UploadFile = File(...)):
    with tempfile.TemporaryDirectory() as tmpdir:
        native_path = os.path.join(tmpdir, "native.wav")
        user_path = os.path.join(tmpdir, "user.wav")

        with open(native_path, "wb") as f:
            f.write(await native.read())

        with open(user_path, "wb") as f:
            f.write(await user.read())

        results = accent_score_engine(native_path, user_path)

    return results

def load_word_json(uploaded_json_path):
    with open(uploaded_json_path, "r") as f:
        data = json.load(f)

    if "words" not in data:
        raise ValueError("JSON must contain a top-level key: 'words'")

    return data["words"]


def extract_segment(audio, start_sec, end_sec, sr=16000):
    start_sample = int(start_sec * sr)
    end_sample = int(end_sec * sr)

    start_sample = max(0, start_sample)
    end_sample = min(len(audio), end_sample)

    if end_sample <= start_sample:
        return np.zeros(int(0.1 * sr))  # fallback 100ms silence

    return audio[start_sample:end_sample]


def wav2vec_embedding_from_audio(audio):
    if len(audio) < 1600:  # <0.1 sec
        audio = np.pad(audio, (0, 1600 - len(audio)))

    inputs = processor_emb(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model_emb(**inputs)

    hidden_states = outputs.last_hidden_state.squeeze(0)
    embedding = hidden_states.mean(dim=0).cpu().numpy()
    return embedding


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

    # timing penalty: if duration mismatch is big, reduce score
    timing_penalty = np.mean(duration_diffs)

    # normalize penalty: assume >0.25 sec mismatch is bad
    timing_score = max(0.0, 100 - (timing_penalty / 0.25) * 100)

    # final combined score
    final_score = 0.75 * pronunciation_score + 0.25 * timing_score

    return round(final_score, 2), round(pronunciation_score, 2), round(timing_score, 2)
