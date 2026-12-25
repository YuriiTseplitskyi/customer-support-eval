FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY shared ./shared
COPY generate ./generate
COPY analyze ./analyze
COPY datasets ./datasets
COPY results ./results

# The default command needs no key: it scores the bundled sample analysis.
CMD ["python", "-m", "analyze.score", "--analysis", "results/analysis/sample_10.jsonl", "--dataset", "datasets/sample_10.jsonl"]
