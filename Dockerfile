FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY app ./app
COPY database ./database
COPY scripts ./scripts
RUN pip install --no-cache-dir . && useradd --uid 10001 --create-home appuser && mkdir /reports && chown appuser /reports
USER appuser
ENV REPORT_UPLOAD_DIR=/reports
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
