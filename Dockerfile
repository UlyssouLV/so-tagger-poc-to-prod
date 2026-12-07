FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY models ./models
RUN pip install --no-cache-dir -e .
EXPOSE 8000
CMD ["uvicorn", "so_tagger.api:app", "--host", "0.0.0.0", "--port", "8000"]
