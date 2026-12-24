FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user . .
RUN chown user /app
USER user
ENV XZTAC_DB=/tmp/xztac.db PORT=7860
EXPOSE 7860
CMD exec gunicorn -w 1 --threads 4 -t 300 -b 0.0.0.0:$PORT app:app
