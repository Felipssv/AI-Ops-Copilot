# Relatório de Cloud, Docker e Deploy no Render (Origem: `upload-on-render` -> `main`)

> **Status:** **Integrada à `main` (`3f56ef6`) e Publicada ao Vivo no Render** — [**https://ai-ops-copilot-0xpk.onrender.com/**](https://ai-ops-copilot-0xpk.onrender.com/)  
> **Suíte de Testes:** **41 passed** (`pytest -v`) e `py_compile` limpo  
> **Memória em Container Docker (512 MB cap):** Pico medido em **430 MB** durante treino completo de 6 modelos em 10.000 linhas  
> **Validação ao Vivo (Modo Cloud Sem Banco + Gemini BYOK):** **100,0% (5/5)** no Teste Rápido (`6,14 s` média | `12,55 s` P95) + endurecimento contra picos transitórios `HTTP 503`/`429` em produção.

---

## 1. Objetivo da Branch

Adaptar o **AI Ops Copilot** — originalmente concebido para execução 100% local com PostgreSQL e Ollama — para publicação segura em nuvem (ex.: Render), mantendo o modo local intacto e atendendo aos seguintes requisitos:

1. Funcionar **sem depender de banco de dados pré-populado** (onboarding instruindo upload CSV ou geração sintética).
2. **Proibir `localStorage`** e nunca gravar chaves de API do usuário em banco, disco ou logs.
3. Permitir **BYOK (*Bring Your Own Key*)** com **Google Gemini**, **Anthropic Claude**, **OpenAI** e **Groq**, mantendo **Ollama (`localhost`)** no modo local.
4. Aceitar uploads CSV reais com proteção rigorosa contra arquivos maliciosos, *DoS* de RAM/disco e *CSV Formula Injection*.

---

## 2. Histórico de Evolução até a `main` (`75355ab` -> Produção)

| Ordem | Commit | Escopo | Resumo |
|---:|---|---|---|
| 1 | `22ac137` | `persistence` | Cria `InMemoryStore` thread-safe com limite de datasets/modelos e evicção FIFO de arquivos no disco |
| 2 | `06d9774` | `data` | Adiciona `validate_uploaded_csv_bytes` em memória antes de gravar no disco |
| 3 | `82e3bc8` | `ml` | Confina `load_model_pipeline` ao diretório autorizado (`artifacts/models`) e parametriza `n_jobs` |
| 4 | `b3d1026` | `agent` | Cria adaptadores BYOK efêmeros (`Gemini`, `Claude`, `OpenAI`, `Groq`) com sanitização de erros |
| 5 | `3abd337` | `api` | Introduz `DEPLOY_MODE=cloud`, bloqueio de `/docs`, semáforos de treino/benchmark e caches limitados |
| 6 | `7ab0d4f` | `dashboard` | Adiciona seletor BYOK na sidebar, download de CSV modelo, trava anti-SSRF e onboarding vazio |
| 7 | `eeb0a12` | `scripts` | Suporta `PORT` e bind em `0.0.0.0` em `scripts/run_app.py` quando em modo cloud |
| 8 | `8a68661` | `e2e` | Adiciona `test_cloud_mode_empty_onboarding_csv_security_and_byok_isolation` |
| 9 | `01c45de` | `security` | Adiciona `LLMSessionVault` com criptografia `Fernet` em RAM, token opaco e TTL deslizante |
| 10 | `04d5cf3` | `agent` | Adiciona validação real em `/v1/models`, extração robusta de JSON e fusão de papéis consecutivos |
| 11 | `b2e9003` | `data` | Blinda todas as 12 colunas do CSV contra payloads/tipos inválidos e cria corte seguro por MB/linhas |
| 12 | `03980e2` | `api` | Expõe `/api/v1/llm/session`, sobe upload cloud para 10 MB com corte automático e adiciona testes E2E |
| 13 | `3bfc352` | `dashboard` | Troca chave persistida em sessão por token opaco (`clear_on_submit=True`) e preserva alertas do chat/upload |
| 14 | `943123e` | `api` | Corrige anotações `OrderedDict` fora de atributos `app.state.*` (Pylance) |
| 15 | `d5cc1f8` | `deps` | Declara `python-dotenv`, `xgboost`, `catboost` e `psycopg[binary]` nas dependências do projeto |
| 16 | `5e38791` | `agent` | Atualiza padrão Gemini para `gemini-flash-latest`, extrai `error.message` JSON e descobre modelos via `/v1/models` |
| 17 | `7de24fc` | `api` | Adiciona lock em `get_store()`, evicção de `_experiments`, semáforo no benchmark síncrono, rate limit 15/min em `/llm/session` e `has_active_model` em `/health` |
| 18 | `648ef85` | `dashboard` | Adiciona dropdown dinâmico de modelos, travas de aba/modelo ausente e suporte `SIGTERM`/`maxUploadSize` em `run_app.py` |
| 19 | `ae5e6de` | `docker` | Cria `Dockerfile` (`python:3.11-slim`, `libgomp1`, não-root `appuser`, `HEALTHCHECK`), `.dockerignore` e `docker-compose.yml` (`mem_limit: 512m`) |
| 20 | `fb82970` | `docs` | Documenta execução Docker e passo a passo de deploy no Render |
| 21 | `3f56ef6` | `merge` | Integra toda a entrega da branch `upload-on-render` na `main` (`--no-ff`) para auto-deploy no Render |
| 22 | `fd393ad` | `agent` | Adiciona `_post_json_with_retry` (`503`/`429`/5xx/rede com backoff `1,5s`/`3,0s`) após pico `HTTP 503` observado ao vivo no Render |

---

## 3. Arquitetura de Segurança e Funcionalidades Implementadas

### 3.1. Cofre Efêmero BYOK (`LLMSessionVault`) e Token Opaco
- **Entrada única:** no formulário `"Validar e Conectar"` (`st.form(..., clear_on_submit=True)`), a API Key é enviada uma única vez para `POST /api/v1/llm/session`.
- **Validação sem gasto de tokens:** a API consulta o endpoint leve `GET /v1/models` do provedor escolhido antes de criar a sessão.
- **Selagem em RAM:** uma chave `Fernet` aleatória é gerada apenas na RAM durante o boot do FastAPI; a chave do usuário é cifrada em memória e associada a um token aleatório (`secrets.token_urlsafe(32)`).
- **Zero exposição no navegador:** assim que conecta, o Streamlit limpa o campo `<input type="password">` do DOM e guarda em `st.session_state["llm_session"]` apenas `{token, provider, model_name, key_hint, expires_at}`.
- **Expiração e revogação:** TTL deslizante padrão de **1200s (20 minutos)** renovado apenas em chamadas reais ao chat/benchmark (consultas passivas de health não renovam o relógio), além de botão **"Desconectar / Revogar Chave"** (`DELETE /api/v1/llm/session`).

### 3.2. Proteção do Upload CSV e Corte Seguro (10 MB / 10.000 linhas)
- **Antes de gravar qualquer byte em disco**, `inspect_uploaded_csv_bytes(...)` valida:
  - Nome, extensão `.csv`, ausência de path traversal (`..`, `/`, `\`) e MIME allowlist.
  - Assinaturas binárias/scripts maliciosos nos primeiros bytes (`MZ`, `\x7fELF`, `PK\x03\x04`, `%PDF`, PNG/JPEG/GIF, HTML, `<script>`, `<?php`, shebang `#!/`).
  - Ausência de bytes nulos (`\x00`), decodificação estrita `utf-8-sig`, máximo de `50` colunas, ausência de colunas duplicadas e presença das 12 colunas oficiais (`REQUIRED_ORDER_COLUMNS`).
  - Inspeção célula a célula nas **12 colunas**: tamanho máximo de `128` caracteres, bloqueio de HTML/`<script>`/`javascript:`, bloqueio de prefixos de fórmula (`=`, `+`, `-`, `@`, `\t`, `\r`) em colunas textuais, verificação numérica em colunas numéricas e tokens booleanos em `is_late`.
- **Descarte de colunas extras:** colunas fora das 12 oficiais (em qualquer posição, inclusive no meio) são ignoradas na leitura (`usecols`) e nunca gravadas em disco.
- **Corte seguro em nuvem:** no modo cloud, o upload aceita até **10 MB** e **10.000 registros**; arquivos válidos maiores têm a leitura interrompida no teto, são cortados na última quebra de linha (`\n`) completa e geram aviso explícito (`truncated: true`, `warning`).

### 3.3. Hardening da API e Machine Learning para Container Restrito
- Swagger/ReDoc/OpenAPI (`/docs`, `/redoc`, `/openapi.json`) desabilitados quando `DEPLOY_MODE=cloud`.
- Handler global `Exception` ocultando tracebacks (retorna apenas HTTP `500` `INTERNAL_SERVER_ERROR`), e mapeamento explícito `429` para concorrência.
- Semáforos limitando treinos de ML e benchmarks simultâneos + `n_jobs=1` em cloud para evitar exaustão de CPU/RAM.
- Confinamento de caminho em `load_model_pipeline` (`Path.resolve().is_relative_to(...)`) e nome de arquivo validado por regex.
- Travamento do campo `URL da API` na sidebar em `DEPLOY_MODE=cloud` (mitiga SSRF via UI).

### 3.4. Dockerização em Contêiner Único e Deploy no Render
- **Imagem enxuta e segura ([`Dockerfile`](../Dockerfile)):** construída sobre `python:3.11-slim` (~130 MB base), instala apenas `libgomp1` (requisito OpenMP do XGBoost), usa cache de camada (`COPY requirements.txt` antes do código), cria grupo/usuário dedicados sem privilégios de `root` (`groupadd --system appgroup && useradd --system --gid appgroup --create-home appuser`), usa `CMD ["python", "scripts/run_app.py"]` em forma `exec` para entregar `SIGTERM` ao PID 1 e define `HEALTHCHECK` duplo (`/api/v1/health` na porta `8000` e `/_stcore/health` na porta `$PORT`).
- **Contexto enxuto ([`.dockerignore`](../.dockerignore)) e limite de RAM ([`docker-compose.yml`](../docker-compose.yml)):** exclui `venv/`, `.git/`, `tests/`, `docs/`, CSVs e `.joblib` locais; testado localmente sob `mem_limit: 512m` com **pico medido de 430 MB** durante treino completo de 6 modelos em 10.000 linhas (~82 MB de margem abaixo do teto de 512 MB do Render Free).
- **Deploy em Produção (`https://ai-ops-copilot-0xpk.onrender.com/`):** publicado como Web Service (Runtime: Docker, Branch: `main`, Health Check Path: `/_stcore/health`, `DEPLOY_MODE=cloud`, `STORAGE_BACKEND=memory`, `LLM_SESSION_TTL_SECONDS=1200`), mantendo o FastAPI privado em `127.0.0.1:8000` e expondo apenas o Streamlit em `0.0.0.0:$PORT`.

### 3.5. Monitoramento de Concorrência e Observabilidade Privada (Fase 6.3a)
- **Logs JSON sanitizados em `stdout` (`observability/logging.py`):** cada requisição HTTP emite `http_request` com `timestamp`, `method`, `path` (sem query strings), `normalized_path`, `status_code`, `duration_ms`, `in_flight` e `rss_mb`, além de `runtime_summary` automático em eventos `429`/`503`/`5xx` e a cada 25 requisições — visível apenas na aba **Logs** do painel do Render, sem registrar headers, API Keys, tokens ou payloads.
- **Endpoints *fail-closed* em nuvem (`observability/metrics.py` + `api/main.py`):** `/api/v1/health` omite `rss_mb` e `in_flight_requests` em `DEPLOY_MODE=cloud`, e `GET /api/v1/metrics/runtime` retorna `404` por padrão em cloud (só liberando mediante header `X-Admin-Token` validado com `secrets.compare_digest` se `ADMIN_METRICS_TOKEN` estiver definido no ambiente).
- **Ferramentas locais de operação:** o expander **Telemetria & Concorrência** na sidebar aparece apenas em `DEPLOY_MODE=local`, e [`scripts/test_concurrency.py`](../scripts/test_concurrency.py) automatiza rajadas paralelas + disputa de semáforo (suportando `--admin-token` / `ADMIN_METRICS_TOKEN`).

---

## 4. Problemas Enxergados até Agora

### 4.A. Problemas identificados e JÁ CORRIGIDOS nesta branch

| # | Problema identificado | Causa raiz | Correção aplicada |
|---|---|---|---|
| 1 | Exposição da API Key no DOM e tráfego por requisição | Input `password` permanecia no DOM e no `st.session_state` sendo reenviado a cada pergunta | Substituído por formulário único com `clear_on_submit=True` + cofre `Fernet` + token opaco + TTL (`01c45de`, `3bfc352`) |
| 2 | Upload gravava colunas extras maliciosas no disco | `csv` original podia conter uma 13ª coluna com fórmula sem ser removida | API passou a gravar somente `df[list(REQUIRED_ORDER_COLUMNS)]` (`3abd337`) |
| 3 | Payloads em colunas numéricas/booleanas e células gigantes passavam no upload | `_check_csv_injection_and_scripts` verificava apenas as 6 colunas textuais | Validação estendida para todas as 12 colunas + limite de 128 chars/célula + bloqueio de cabeçalhos duplicados (`b2e9003`) |
| 4 | Copiloto "não respondia" e escondia o erro | `st.rerun()` rodava mesmo quando `/agent/chat` retornava erro, apagando o `st.error(...)` e deixando mensagem solta no histórico | Só adiciona mensagens e chama `st.rerun()` em sucesso; exibe `st.spinner`, aviso de dataset não validado e detalhes sanitizados (`04d5cf3`, `3bfc352`) |
| 5 | Falhas silenciosas de formato/alternância em APIs externas | Provedores em nuvem podem envolver JSON em prosa ou rejeitar papéis `user`/`user` consecutivos | Adicionado recorte do JSON (`{...}`) e `_merge_consecutive_messages` (`04d5cf3`) |
| 6 | Arquivos válidos > 5 MB / 10k linhas eram barrados | Limite rígido rejeitava datasets maiores úteis para demonstração | Teto ajustado para **10 MB** com corte automático seguro na fronteira de linha e aviso explícito (`b2e9003`, `03980e2`) |
| 7 | Riscos encontrados na varredura de segurança | `joblib.load` sem confinamento, `n_jobs=-1`, `httpx.Client` sem `close`, caches/jobs sem limite e `/docs` aberto | Corrigidos em `82e3bc8`, `b3d1026`, `3abd337`, `7ab0d4f` |
| 8 | Erro Pylance em `api/main.py` (`reportInvalidTypeForm`) | Anotações `OrderedDict[...]` diretamente em atributos `app.state.*` | Movidas para variáveis locais tipadas (`943123e`) |
| 9 | HTTP 404 no Gemini + erro upstream truncado + falta de seletor de modelo | `gemini-2.5-flash` descontinuado em 01/12/2026; URL Mozilla no texto do `httpx` cortava `error.message` | Padrão alterado para `gemini-flash-latest`, parser direto de `error.message` (dict/lista), auto-descoberta via `/v1/models` e dropdown de modelos na sidebar — validado ao vivo com **100% (5/5)** no Teste Rápido |
| 10 | Abas e benchmark disparavam erros sem dataset validado ou modelo treinado | `Analytics` rodava `/overview` no dataset recém-enviado e `Benchmark` falhava `Q15` sem modelo ativo | Adicionadas travas `is_selected_validated` nas 4 abas + flag `has_active_model` em `/health` com aviso nas abas `ML` e `Benchmark` |
| 11 | Race condition, vazamento em `_experiments`, concorrência e shutdown Render | `get_store()` sem `Lock`, `_experiments` sem limpeza na evicção FIFO, `/benchmarks/agent` síncrono sem semáforo, falta de rate limit em `/llm/session`, `python-dotenv` ausente das deps, `SIGTERM` e `--server.maxUploadSize` ausentes em `run_app.py` | Todos corrigidos e cobertos na suíte `pytest -v` (`7de24fc`, `648ef85`, `d5cc1f8`) |
| 12 | Erro `HTTP 503` transitório do Gemini em produção no Render | Picos temporários de demanda na API gratuita/pública do Gemini fizeram a `Q01` falhar uma vez no benchmark ao vivo (4 outras categorias passaram em `1,83 s` média) | Adicionado `_post_json_with_retry` (até 2 retentativas, backoff `1,5s`/`3,0s`) e mensagens específicas de `503`/`429` em `OpenAICompatibleAdapter` e `AnthropicAdapter` (**35 passed**) |

---

### 4.B. Itens Opcionais e Trade-offs Conhecidos em Produção (Render Free)

1. **Validação operacional ao vivo opcional em `Claude`, `OpenAI` e `Groq`**
   - O fluxo completo com corte em 10.000 linhas + Copiloto + ML + Teste Rápido (**100% / 5-5**) foi validado ao vivo com **Google Gemini**, além do deploy público no Render. Testes com chaves reais de `Claude`, `OpenAI` e `Groq` seguem opcionais (endpoints cobertos hoje via `httpx.MockTransport` na suíte `pytest`).
2. **Trade-offs inerentes ao plano gratuito (Render Free 512 MB)**
   - **Cold start:** após ~15 minutos sem tráfego, o container hiberna e leva ~40–60s para despertar na primeira requisição.
   - **Estado efêmero em processo único:** o `InMemoryStore` limpa datasets, modelos treinados e sessões BYOK quando o container reinicia ou hiberna; caso o mesmo serviço esteja aberto sem sessão BYOK isolada, tokens opacos continuam estritamente isolados por visitante (`X-LLM-Session-Token`).
