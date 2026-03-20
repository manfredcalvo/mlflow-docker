FROM python:3.10-slim

WORKDIR /app

COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/server.py .

# Model artifacts are copied in during CI/CD build
COPY model/ /app/model/

EXPOSE 5000

ENV MODEL_PATH=/app/model
ENV PORT=5000

CMD ["python", "server.py"]
