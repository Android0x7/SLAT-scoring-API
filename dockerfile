FROM python:3.10-slim

WORKDIR /app

# librosa dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Pre-download wav2vec models at build time (recommended)
RUN python -c "from transformers import Wav2Vec2Processor, Wav2Vec2Model, Wav2Vec2ForCTC; \
Wav2Vec2Processor.from_pretrained('facebook/wav2vec2-base-960h'); \
Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h'); \
Wav2Vec2Processor.from_pretrained('facebook/wav2vec2-large-960h-lv60-self'); \
Wav2Vec2ForCTC.from_pretrained('facebook/wav2vec2-large-960h-lv60-self')"

COPY app.py .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
