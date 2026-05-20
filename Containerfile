FROM pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY classifier_server.py .
COPY candidate_labels.json .

EXPOSE 8000
ENTRYPOINT ["python", "classifier_server.py"]
CMD ["--labels", "candidate_labels.json", "--top-k", "5"]
