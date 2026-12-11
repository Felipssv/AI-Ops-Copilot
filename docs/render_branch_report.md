# Relatório da Branch `upload-on-render` — Preparação Cloud, Segurança BYOK e Problemas Identificados

> **Branch:** `upload-on-render` (baseada em `main` @ `75355ab`)  
> **Último commit de código/teste:** `3bfc352` (13 commits dedicados sobre a `main`)  
> **Suíte de Testes:** **33 passed** (`pytest -v`) e `py_compile` limpo  
> **Escopo adiado propositalmente:** `Dockerfile` e deploy efetivo no Render (aguardando validação operacional dos provedores BYOK e ambiente com Docker/WSL habilitado).

---

## 1. Objetivo da Branch

Adaptar o **AI Ops Copilot** — originalmente concebido para execução 100% local com PostgreSQL e Ollama — para publicação segura em nuvem (ex.: Render), mantendo o modo local intacto e atendendo aos seguintes requisitos:

1. Funcionar **sem depender de banco de dados pré-populado** (onboarding instruindo upload CSV ou geração sintética).
2. **Proibir `localStorage`** e nunca gravar chaves de API do usuário em banco, disco ou logs.
3. Permitir **BYOK (*Bring Your Own Key*)** com **Google Gemini**, **Anthropic Claude**, **OpenAI** e **Groq**, mantendo **Ollama (`localhost`)** no modo local.
4. Aceitar uploads CSV reais com proteção rigorosa contra arquivos maliciosos, *DoS* de RAM/disco e *CSV Formula Injection*.

---

## 2. Histórico de Commits da Branch (`main..HEAD`)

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

---

### 4.B. Problemas EM ABERTO (para investigação e próxima etapa)

1. **HTTP 404 no Google Gemini com o modelo padrão `gemini-2.5-flash` (Prioridade Alta)**
   - **Sintoma observado em teste manual:**
     ```text
     [LLM_UNAVAILABLE] Falha ao consultar o provedor 'gemini'. Verifique sua API Key e cota.
     (HTTP 404 — Client error '404 Not Found' for url 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions' ...)
     ```
   - **Causa provável identificada na documentação oficial do Gemini:** `gemini-2.5-flash` foi marcado como descontinuado e com acesso restrito a partir de **1º de dezembro de 2026**. Contas/chaves sem acesso legado recebem `404` ao chamar esse modelo.
   - **Solução planejada (ainda não aplicada):**
     - Alterar o modelo padrão do Gemini em `DEFAULT_PROVIDER_MODELS` (`llm_provider.py`) e `_PROVIDER_OPTIONS` (`dashboard.py`) de `"gemini-2.5-flash"` para `"gemini-flash-latest"` (ou outro alias atual suportado pela conta).
     - Aproveitar a chamada já existente de `GET .../models` em `verify_credentials()` para retornar a lista real de `available_models` compatíveis com a chave do usuário, popular um seletor de modelo na sidebar e selecionar automaticamente um modelo compatível caso o padrão não esteja liberado para aquela chave.

2. **Mensagem de erro upstream truncada no meio (`| [{ "error": {`) (Prioridade Alta)**
   - **Sintoma observado em teste manual:** ao formatar o erro HTTP no adaptador, `_http_error_reason` concatena o texto padrão do `httpx` (`Client error '404 Not Found' for url '...' For more information check: https://developer.mozilla.org/... | `) antes do JSON da API, e o recorte de 220 caracteres no Streamlit corta exatamente antes da propriedade `"message"` do provedor externo.
   - **Solução planejada:** extrair diretamente `error.message` do corpo JSON da resposta (tanto no formato dict `{"error": {"message": ...}}` quanto no formato lista `[{"error": {"message": ...}}]` retornado pelo endpoint Gemini OpenAI-compatível), descartando o boilerplate da URL do Mozilla no erro exibido ao usuário.

3. **Falta de validação operacional ao vivo nos 4 provedores BYOK (Prioridade Média)**
   - Até o momento os adaptadores `Gemini`, `Claude`, `OpenAI` e `Groq` foram validados em testes automatizados via `httpx.MockTransport`. Ainda é necessário validar ponta a ponta com chaves reais:
     - Se `response_format: {"type": "json_object"}` e a lista de `available_models` funcionam sem atrito em todos os modelos atuais dos 4 provedores.
     - Se o **Benchmark Rápido (5 perguntas)** e o **Completo (30 perguntas)** atingem o mesmo nível de aprovação/latência com modelos BYOK em nuvem.

4. **Alinhamento do limite de upload no servidor Streamlit + criação do `Dockerfile` (Prioridade Média)**
   - O `Dockerfile` ficou propositalmente para o final (ambiente atual sem permissão de atualização de WSL para Docker).
   - Ao criar o `Dockerfile` e o comando de inicialização no Render, será importante alinhar `--server.maxUploadSize` do Streamlit (ex.: `15` MB) para evitar desperdício de upload no browser, além de garantir que FastAPI e Streamlit subam sob o mesmo container com `DEPLOY_MODE=cloud` e `STORAGE_BACKEND=memory` (quando não houver Postgres configurado).

5. **Limitações estruturais conhecidas em hospedagem gratuita (Render Free — 512 MB RAM)**
   - **Estado compartilhado em processo único:** usando `InMemoryStore` sem autenticação multi-tenant, datasets e modelos em memória existem por instância do backend — adequado apenas para demonstração pública (mitigado pelo aviso de não enviar dados confidenciais, enquanto as API Keys BYOK permanecem isoladas por token opaco).
   - **Volatilidade em restart / sleep:** em plano gratuito do Render, se o container hibernar ou reiniciar, os datasets em memória, modelos treinados e sessões no `LLMSessionVault` são zerados (comportamento esperado e seguro para chaves).
   - **Memória durante treino de 6 modelos:** embora mitigado com corte em 10.000 linhas e `n_jobs=1`, vale monitorar o pico de RAM do container (especialmente `XGBoost` + `CatBoost` + `Streamlit` + `FastAPI` juntos dentro de 512 MB) assim que o Docker estiver disponível.
