FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt setup_models.py ./
# Models download once, during the build — the image then runs offline.
RUN pip install --no-cache-dir --timeout 300 --retries 10 -r requirements.txt && python setup_models.py
COPY app/ ./app/
COPY static/ ./static/
ENV APP_PORT=8000
EXPOSE 8000
CMD ["python3", "app/server.py"]
