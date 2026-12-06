FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY watchlist ./watchlist
COPY streamlit_app.py .
COPY .streamlit ./.streamlit
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "-m", "streamlit", "run", "streamlit_app.py", "--server.address", "0.0.0.0", "--server.port", "8000", "--server.headless", "true"]
