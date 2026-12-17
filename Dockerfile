FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860
COPY pyproject.toml README.md LICENSE ./
COPY epidebug ./epidebug
COPY web ./web
COPY test_cases ./test_cases
COPY scripts ./scripts
COPY mock_data ./mock_data
RUN pip install --no-cache-dir -e ".[web]"
EXPOSE 7860
CMD ["sh", "-c", "uvicorn web.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
