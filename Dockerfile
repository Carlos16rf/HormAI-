FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend ./backend
COPY frontend ./frontend
EXPOSE 5000
CMD ["gunicorn", "--chdir", "backend", "-b", "0.0.0.0:5000", "app:app"]
