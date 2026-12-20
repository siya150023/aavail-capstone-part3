FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/models \
    LOG_DIR=/app/logs \
    DATA_DIR=/app/data/cs-train \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p /app/models /app/logs /app/data

# The unit tests are bundled in the image and executed at build time:
# a failing test => no image.  Disable with --build-arg RUN_TESTS=0
ARG RUN_TESTS=1
RUN if [ "$RUN_TESTS" = "1" ]; then python run-tests.py; fi

EXPOSE 8080
VOLUME ["/app/models", "/app/logs", "/app/data"]

# several workers => several requests in parallel; the model is re-loaded automatically
# whenever /train (in any worker) writes a new model file
CMD ["gunicorn", "-b", "0.0.0.0:8080", "-w", "2", "--threads", "4", "--timeout", "900", "app:app"]
