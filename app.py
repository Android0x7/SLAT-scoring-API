import os
import io
import base64
import traceback
import numpy as np
import torch
import librosa
import parselmouth
import matplotlib.pyplot as plt
from typing import Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import Wav2Vec2Processor, Wav2Vec2Model, Wav2Vec2ForCTC
from scipy.spatial.distance import cosine
from scipy.interpolate import interp1d

app = FastAPI()

# Configure CORS - must be added as the first middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    max_age=600,
)

# ================================
# Load Torch Models (Once)
# ================================

MODEL_NAME = "facebook/wav2vec2-base-960h"

processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
embedding_model = Wav2Vec2Model.from_pretrained(MODEL_NAME)
ctc_model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)

embedding_model.eval()
ctc_model.eval()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
embedding_model.to(DEVICE)
ctc_model.to(DEVICE)


# =========================================
# Utility: Load Audio
# =========================================

def load_audio(file_bytes, sr=16000):
    y, _ = librosa.load(io.BytesIO(file_bytes), sr=sr)
    return y


# =========================================
# EMBEDDING SIMILARITY
# =========================================

def get_embedding(audio):
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = embedding_model(**inputs)

    embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy()[0]
    return embedding


def embedding_similarity(a1, a2):
    e1 = get_embedding(a1)
    e2 = get_embedding(a2)
    return 1 - cosine(e1, e2)


# =========================================
# GOP-like Score
# =========================================

def gop_score(audio):
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = ctc_model(**inputs).logits

    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    confidence = torch.exp(log_probs.max(dim=-1).values).mean().item()
    return confidence


# =========================================
# Pitch / Energy / Rhythm
# =========================================

def pitch_similarity(a1, a2):
    f0_1 = librosa.yin(a1, fmin=50, fmax=300)
    f0_2 = librosa.yin(a2, fmin=50, fmax=300)

    f0_1 = f0_1[~np.isnan(f0_1)]
    f0_2 = f0_2[~np.isnan(f0_2)]

    if len(f0_1) == 0 or len(f0_2) == 0:
        return 0.0

    min_len = min(len(f0_1), len(f0_2))
    f0_1 = f0_1[:min_len]
    f0_2 = f0_2[:min_len]

    return 1 - cosine(f0_1, f0_2)


def energy_similarity(a1, a2):
    e1 = librosa.feature.rms(y=a1)[0]
    e2 = librosa.feature.rms(y=a2)[0]

    min_len = min(len(e1), len(e2))
    return 1 - cosine(e1[:min_len], e2[:min_len])


def rhythm_similarity(a1, a2):
    onset1 = librosa.onset.onset_detect(y=a1, sr=16000)
    onset2 = librosa.onset.onset_detect(y=a2, sr=16000)

    return 1 - abs(len(onset1) - len(onset2)) / max(len(onset1), len(onset2), 1)


# =========================================
# NEW PROSODY NORMALIZED COMPARISON
# =========================================

def prosody_similarity_with_overlay(a1, a2):
    snd1 = parselmouth.Sound(a1, sampling_frequency=16000)
    snd2 = parselmouth.Sound(a2, sampling_frequency=16000)

    pitch1 = snd1.to_pitch()
    pitch2 = snd2.to_pitch()

    p1 = pitch1.selected_array["frequency"]
    p2 = pitch2.selected_array["frequency"]

    p1 = p1[p1 > 0]
    p2 = p2[p2 > 0]

    if len(p1) == 0 or len(p2) == 0:
        return 0.0, None

    # Normalize pitch contours
    p1 = (p1 - np.mean(p1)) / np.std(p1)
    p2 = (p2 - np.mean(p2)) / np.std(p2)

    # Interpolate to same length
    x_old1 = np.linspace(0, 1, len(p1))
    x_old2 = np.linspace(0, 1, len(p2))
    x_new = np.linspace(0, 1, 200)

    p1_interp = interp1d(x_old1, p1)(x_new)
    p2_interp = interp1d(x_old2, p2)(x_new)

    similarity = 1 - cosine(p1_interp, p2_interp)

    # Create overlay image
    plt.figure(figsize=(8,4))
    plt.plot(x_new, p1_interp, label="Reference")
    plt.plot(x_new, p2_interp, label="User", alpha=0.7)
    plt.legend()
    plt.title("Normalized Pitch Contour Overlay")

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)

    img_base64 = base64.b64encode(buf.read()).decode("utf-8")

    return similarity, img_base64


# =========================================
# MAIN ENGINE
# =========================================

def accent_score_engine(ref_audio, user_audio):

    emb_sim = embedding_similarity(ref_audio, user_audio)
    gop = gop_score(user_audio)
    pitch_sim = pitch_similarity(ref_audio, user_audio)
    energy_sim = energy_similarity(ref_audio, user_audio)
    rhythm_sim = rhythm_similarity(ref_audio, user_audio)
    prosody_sim, overlay_img = prosody_similarity_with_overlay(ref_audio, user_audio)

    final_score = (
        0.40 * emb_sim +
        0.25 * gop +
        0.10 * pitch_sim +
        0.10 * rhythm_sim +
        0.10 * prosody_sim +
        0.05 * energy_sim
    )

    return {
        "embedding_similarity": float(emb_sim),
        "gop_score": float(gop),
        "pitch_similarity": float(pitch_sim),
        "energy_similarity": float(energy_sim),
        "rhythm_similarity": float(rhythm_sim),
        "prosody_similarity": float(prosody_sim),
        "final_accent_score": float(final_score),
        "prosody_overlay_image_base64": overlay_img
    }


# =========================================
# API ENDPOINTS
# =========================================

@app.post("/accent-score")
async def accent_score(
    reference_audio: UploadFile = File(...),
    user_audio: UploadFile = File(...),
    native_words: Optional[UploadFile] = File(None),
    user_words: Optional[UploadFile] = File(None)
):
    try:
        ref_bytes = await reference_audio.read()
        user_bytes = await user_audio.read()
        
        # Read transcription files if provided
        native_words_data = None
        user_words_data = None
        if native_words:
            native_words_data = json.loads(await native_words.read())
        if user_words:
            user_words_data = json.loads(await user_words.read())

        ref_audio = load_audio(ref_bytes)
        user_audio_arr = load_audio(user_bytes)

        result = accent_score_engine(ref_audio, user_audio_arr)
        
        # Add transcription data to result if provided
        if native_words_data:
            result["native_transcription"] = native_words_data
        if user_words_data:
            result["user_transcription"] = user_words_data

        return result
    except Exception as e:
        print(f"Error in /accent-score: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/accent-score-with-timestamps")
async def accent_score_with_timestamps(
    reference_audio: UploadFile = File(...),
    user_audio: UploadFile = File(...),
    native_words: Optional[UploadFile] = File(None),
    user_words: Optional[UploadFile] = File(None)
):
    try:
        ref_bytes = await reference_audio.read()
        user_bytes = await user_audio.read()
        
        # Read transcription files if provided
        native_words_data = None
        user_words_data = None
        if native_words:
            native_words_data = json.loads(await native_words.read())
        if user_words:
            user_words_data = json.loads(await user_words.read())

        ref_audio = load_audio(ref_bytes)
        user_audio_arr = load_audio(user_bytes)

        result = accent_score_engine(ref_audio, user_audio_arr)

        # Placeholder for word-level timestamps (keep backward compatibility)
        result["word_level_scores"] = []
        
        # Add transcription data to result if provided
        if native_words_data:
            result["native_transcription"] = native_words_data
        if user_words_data:
            result["user_transcription"] = user_words_data

        return result
    except Exception as e:
        print(f"Error in /accent-score-with-timestamps: {str(e)}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")