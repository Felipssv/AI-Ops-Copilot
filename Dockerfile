# 1. Sistema operacional base com Python 3.11 (slim = enxuto, ~130 MB, compatível com libs de ML)
FROM python:3.11-slim

# 2. Variáveis de ambiente padrão dentro do container
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    DEPLOY_MODE=cloud \
    STORAGE_BACKEND=memory \
    LLM_SESSION_TTL_SECONDS=1200 \
    PORT=8501

# 3. Biblioteca Linux OpenMP exigida pelo XGBoost (limpa o cache do apt para não engordar a imagem)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 4. Define a pasta de trabalho dentro do container (equivalente a `mkdir /app && cd /app`)
WORKDIR /app

# 5. Instala dependências ANTES de copiar o código (para o Docker cachear esta camada pesada)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. Copia apenas o código necessário da sua app
COPY pyproject.toml .
COPY src/ ./src/
COPY app/ ./app/
COPY scripts/ ./scripts/

# 7. Cria pastas de runtime e usuário sem privilégio de root (segurança em produção)
RUN mkdir -p data/samples data/generated artifacts/models artifacts/reports \
    && groupadd --system appgroup \
    && useradd --system --gid appgroup --create-home appuser \
    && chown -R appuser:appgroup /app
USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.getenv('PORT', '8501'); urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3); urllib.request.urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=3)"

EXPOSE 8501

CMD ["python", "scripts/run_app.py"]