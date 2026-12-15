# Start from a small Python image
FROM python:3.13-slim
WORKDIR /app
# Install libraries first, so Docker can reuse this step next time
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
# Use the cloud's port if it gives one, otherwise 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]