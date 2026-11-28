# TerraModel deployment image (Week 13).
# One image serves both the API and the dashboard; docker-compose picks the command.
#
#   docker build -t terramodel .
#   docker run -p 8000:8000 terramodel                       # API
#   docker run -p 8501:8501 terramodel streamlit             # dashboard (in-process engine)
#
# The build trains the models (make dl) so the container starts ready. Because the
# seed is unpinned, every image build produces fresh models and fresh metrics.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=3 PYTHONPATH=/app
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends make git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train inside the image so the API has models on first start.
RUN make dl

EXPOSE 8000 8501
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["api"]
