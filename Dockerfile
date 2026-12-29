FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY streamlit_app.py ./streamlit_app.py
COPY data/sample ./data/sample
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e . \
    && mkdir -p /app/data/raw /app/data/processed

EXPOSE 8000 8501

CMD ["uvicorn", "voiceofchurn.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
