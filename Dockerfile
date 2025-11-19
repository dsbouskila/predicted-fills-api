FROM python:3.11-slim

WORKDIR /app

# Install requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy API code
COPY alerts_api.py .

# Copy all CSV files in the folder
COPY *.csv ./

EXPOSE 8000

CMD ["uvicorn", "alerts_api:app", "--host", "0.0.0.0", "--port", "8000"]
