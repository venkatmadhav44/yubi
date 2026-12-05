FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY data/ ./data/
COPY tests/ ./tests/

RUN pip install --no-cache-dir .

CMD ["sh", "-c", "python data/generate_sample.py --output-dir data/sample --seed 42 && python -m src.pipeline --data-dir data/sample --output-dir outputs"]
