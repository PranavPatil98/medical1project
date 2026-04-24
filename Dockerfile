FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
# Flask needs to run on port 7860 for Hugging Face
CMD ["gunicorn", "-b", "0.0.0.0:7860", "app:app"]