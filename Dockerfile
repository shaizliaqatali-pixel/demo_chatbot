FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py streamlit_app.py start.sh .
RUN chmod +x start.sh
EXPOSE 7860
CMD ["/app/start.sh"]