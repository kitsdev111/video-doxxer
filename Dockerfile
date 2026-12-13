FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir -e ".[ytdlp]"

ENV VIDEODOXXER_DATA_DIR=/app/data
EXPOSE 8000

CMD ["videodoxxer", "serve", "--host", "0.0.0.0", "--port", "8000"]
