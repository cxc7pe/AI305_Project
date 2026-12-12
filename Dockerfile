FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY app.py .
COPY models ./models
EXPOSE 5000
CMD ["python", "app.py"]