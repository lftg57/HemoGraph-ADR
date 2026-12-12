FROM python:3.14.0-slim
WORKDIR duplex
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY *.py *.yaml *.toml .
ENTRYPOINT ["python", "laboratory.py"]
CMD ["--help"]
