FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m -u 1000 stockuser
USER stockuser
EXPOSE 8000
CMD ["python", "app.py"]  # Changed from main.py to app.py for web version