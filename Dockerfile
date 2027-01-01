FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY sechoir/ sechoir/
COPY models/ models/
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "sechoir.api:app", "--host", "0.0.0.0", "--port", "8000"]
