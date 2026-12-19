# Build from the repository root:  docker build --platform linux/amd64 -f lab3/Dockerfile -t cifar-serverless .
FROM python:3.12-slim

WORKDIR /app
COPY lab3/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# the weights are part of the image, so a cold start downloads nothing extra
COPY models/lab3 /app/model
COPY lab3/app.py .

ENV MODEL_DIR=/app/model PYTHONUNBUFFERED=1
USER nobody
EXPOSE 8080
# one process per container: the platform scales by adding containers
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
