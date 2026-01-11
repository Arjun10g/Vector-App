FROM python:3.11-slim

# Good defaults for containers
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install deps first (better caching)
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy your app code
COPY . .

# Render provides $PORT; locally we’ll default to 8501
CMD streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-8501}
