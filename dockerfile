FROM python:3.10-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    libasound2 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (cache layer)
COPY requirements.txt .

RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Pre-download wav2vec model (cached layer)
RUN python -c "from transformers import Wav2Vec2Processor, Wav2Vec2Model; \
Wav2Vec2Processor.from_pretrained('facebook/wav2vec2-base-960h'); \
Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h')"

# Copy code (will be overridden in dev via volume mount)
COPY app.py .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]