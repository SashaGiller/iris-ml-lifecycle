# CPU-only API. Build after preparing the model and release reports.
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 IRIS_CANDIDATE=logreg_v1 IRIS_LOG_LEVEL=INFO
COPY requirements-stage1.txt requirements-stage5.txt ./
RUN pip install --no-cache-dir -r requirements-stage1.txt -r requirements-stage5.txt
COPY data/ ./data/
COPY eval/ ./eval/
COPY models/ ./models/
COPY reports/ ./reports/
COPY pipeline/ ./pipeline/
COPY app/ ./app/
USER 10001
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
