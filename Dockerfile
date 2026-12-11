FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY ticketocr ./ticketocr
RUN pip install --no-cache-dir .

RUN useradd --uid 10001 --no-create-home app
USER 10001

ENV TICKET_VLM=mock MAX_CONCURRENCY=4 REVIEW_THRESHOLD=0.8
EXPOSE 8080
CMD ["uvicorn", "ticketocr.api:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
