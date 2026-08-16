FROM python:3.11-slim

# opencv-python-headless needs libGL-free runtime; slim + headless keeps it small
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python scripts/make_synthetic.py

EXPOSE 7860
CMD ["python", "app.py"]
