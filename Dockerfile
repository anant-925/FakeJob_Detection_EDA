FROM python:3.11

WORKDIR /app

COPY . .

RUN pip install --upgrade pip
RUN pip install --default-timeout=100 --retries=10 \
    pandas numpy scikit-learn scipy pyarrow matplotlib seaborn jupyter textblob
EXPOSE 8888

CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]