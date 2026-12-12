# 部署与验收指南

本指南面向个人研究展示和单机 RTX 3090 部署。Kubernetes、服务网格和多机高可用不属于当前必要范围。

## 1. 前置条件

- Linux x86_64，NVIDIA 驱动能够运行 CUDA 12.x 应用。
- RTX 3090 24GB；启动前至少预留 20GB 显存。
- Python 3.12、Node.js 22、pnpm 10。
- 代码和全部运行数据位于当前用户有权限的目录。

## 2. 获取源码

```bash
cd "$MULTIPERSONAL_LAB_ROOT"
git clone https://github.com/despaoy/multi-personal-chat.git
cd multi-personal-chat
git status -sb
```

服务器工作区非干净时，不要直接执行 `git pull`。先保存实验文件，再同步。

## 3. 激活环境

```bash
source "$MULTIPERSONAL_LAB_ROOT"/activate_qqchat.sh
python --version
python -m pip check
node --version
pnpm --version
```

预期至少满足 Python 3.12、Node.js 22，且 `pip check` 不报告冲突。

## 4. 配置

配置文件按运行模式分开，仓库根目录 `.env` 不作为约定入口。

### 4.1 裸机模式

```bash
cd "$MULTIPERSONAL_LAB_ROOT/multi-personal-chat"
cp .env.example backend/.env
chmod 600 backend/.env
```

后端只从 `backend/.env` 加载配置。必须修改：

- `JWT_SECRET`
- `ENCRYPTION_KEY`
- `ASTRBOT_INTEGRATION_TOKEN`
- `ALLOWED_ORIGINS`
- `MODEL_PROVIDER=vllm`
- `VLLM_BASE_URL=http://127.0.0.1:8001`
- `BASE_MODEL_PATH="$MULTIPERSONAL_LAB_ROOT"/runtime/models/Qwen3-8B-Instruct`
- `LORA_PATH="$MULTIPERSONAL_LAB_ROOT"/runtime/loras`
- `VLLM_LORA_ROOT="$MULTIPERSONAL_LAB_ROOT"/runtime/loras`
- `EMBEDDING_MODEL_PATH="$MULTIPERSONAL_LAB_ROOT"/runtime/models/paraphrase-multilingual-MiniLM-L12-v2`
- `RERANKER_MODEL_PATH="$MULTIPERSONAL_LAB_ROOT"/runtime/models/bge-reranker-v2-m3`
- `RERANKER_DEVICE=auto` 默认按可用设备选择。需要把重排留在 CPU 时设为 `cpu`，也可显式指定 `cuda:0` 等设备。
- 原作资料启用模型重排时，每个 API 进程最多同时执行两次。`CHARACTER_SOURCE_RERANK_TIMEOUT_SECONDS` 默认 25 秒，限制这一轮等待模型重排的时间。名额已满、超时或结果无效时，本轮停止并提示重排失败原因。主动关闭重排时，按字面匹配和混合检索顺序选择已核实原文。
- `CHARACTER_RAG_INDEX_ROOT="$MULTIPERSONAL_LAB_ROOT"/runtime/rag/character_knowledge_index_v3`
- `CHARACTER_RAG_ABSTAIN_THRESHOLD=0.25`

Next.js 本地启动如需覆盖 `BACKEND_URL`，写入仓库根目录 `.env.local`，不要写入根目录 `.env`。

### 4.2 Docker Compose 模式

`deploy/scripts/start_all.sh docker` 使用 Compose 的 `up --wait --wait-timeout 300` 等待实际服务的健康检查，要求支持该选项的 Docker Compose v2。服务失败或超时会以非零状态退出，不再依赖手写容器名清单，也不会将未就绪报告为启动成功。

生产 PostgreSQL 首次启动或版本升级时，先按[启动顺序](#6-启动顺序)完成数据库迁移，再执行一键启动。

```bash
cd "$MULTIPERSONAL_LAB_ROOT/multi-personal-chat"
cp .env.example deploy/.env
chmod 600 deploy/.env
```

从 `deploy/` 运行 Compose 时，`deploy/.env` 提供插值默认值，shell 中已导出的同名变量优先。复制后至少设置：[Compose 环境变量优先级](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/#ways-to-set-variables-with-interpolation)

- `ENVIRONMENT=production`
- `PG_PASSWORD=<强随机密码>`
- `JWT_SECRET=<至少 32 字符的强随机值>`
- `ENCRYPTION_KEY=<URL-safe Base64 编码的 32 字节随机密钥>`
- `ASTRBOT_INTEGRATION_TOKEN=<至少 32 字符的强随机值>`
- `ALLOWED_ORIGINS=https://<实际管理台域名>`

标准 Compose 通过 `PG_HOST/PG_USER/PG_PASSWORD/PG_DATABASE` 传递数据库配置，后端会使用结构化 URL 构造器安全编码密码；不要再把原始 `PG_PASSWORD` 手工拼接进 `DATABASE_URL`。裸机如使用完整 `DATABASE_URL`，其中的保留字符必须先做 URL 编码。
标准 Compose 把同一个 `deploy/data/loras` 分别挂载为后端的 `/app/loras` 和 vLLM 的 `/loras`。这两个容器内路径有意不同，不应改成字面相同。

模型文件放在 `deploy/data/models/Qwen3-8B-Instruct-AWQ`；不要把宿主机模型路径误写成容器内路径。

生产或公开网络禁止空 token、默认 JWT 密钥和宽泛 CORS。

#### Compose 使用云端模型

从 `deploy/` 运行时，将 `OPENAI_COMPAT_BASE_URL`、`OPENAI_COMPAT_MODEL`、`OPENAI_COMPAT_API_KEY` 配置在受保护的 Compose 环境中。先完成 PostgreSQL 迁移，再叠加云端配置启动。云端配置需要 Compose v2.24.4 或更新版本。[Compose 文件合并规则](https://docs.docker.com/reference/compose-file/merge/#replace-value)

```bash
docker compose -f docker-compose.yml -f docker-compose.cloud.yml up -d --wait
```

此配置默认启动 PostgreSQL、Redis、API、网页和 Nginx，不调度 vLLM。需要聊天 worker 时，以同一组配置叠加 `--profile character-chat`，按[启动顺序](#6-启动顺序)设置 Temporal。API 与 worker 使用同一云端接入配置。该环境没有本地生成模型时，本地限定会话会提示缺少本地模型，保留其网络限制。已运行环境切换模型应另行安排停机和验证。

#### 隔离开发环境中的角色聊天

从仓库根目录使用 [角色开发配置](../../deploy/docker-compose.character-dev.yml)。这是允许云端处理的独立测试环境，使用测试账号和数据。网页只绑定 `127.0.0.1:18080`，开发模式允许注册，首个账号为管理员。不要把这个端口暴露到公网。若在实验室服务器运行，先确认 Docker 的数据、构建缓存和卷均位于 `/home/boot/lhm/` 下，否则请在本机运行此配置。

1. 在仓库外创建仅本人可读的环境文件，将其绝对路径赋给 `DEV_ENV`。在实验室服务器上，文件和运行目录均须位于 `/home/boot/lhm/`。使用上文的四项独立凭据 `PG_PASSWORD`、`JWT_SECRET`、`ENCRYPTION_KEY`、`ASTRBOT_INTEGRATION_TOKEN`，设置 `ALLOWED_ORIGINS=http://127.0.0.1:18080`。请检查当前 shell 中是否已有同名变量，避免覆盖文件中的测试设置。
2. 填入云端接入的三个 `OPENAI_COMPAT_*` 变量和 `OPENAI_COMPAT_CONTEXT_WINDOW_TOKENS`。例如，项目的 DeepSeek 开发配置使用 `https://api.deepseek.com`、`deepseek-flash` 和 `1000000`。默认聊天、记忆、关系和摘要共用该提供商和窗口。可按下文为关系和摘要分别指定模型。切换模型时请一起核对窗口。仅本地会话仍禁止云端处理。
3. 另备容器可达的独立 Temporal 和 OpenSearch 实例。将 `DEV_TEMPORAL_ADDRESS` 设为主机及端口，将 `DEV_SEARCH_URL` 设为带协议的服务地址。按需提供 `DEV_TEMPORAL_NAMESPACE`、`DEV_TEMPORAL_TLS`、`DEV_TEMPORAL_API_KEY` 和 `DEV_SEARCH_USERNAME`、`DEV_SEARCH_PASSWORD`。不要使用生产服务或容器自身的回环地址。将本地嵌入模型放在 `deploy/data/models/paraphrase-multilingual-MiniLM-L12-v2/`。
4. 在 POSIX shell 中运行以下命令。项目名隔离 PostgreSQL、Redis 和应用数据卷。迁移仅针对新建的开发数据库。预检使用静默模式，避免把展开的凭据输出到终端。

```bash
dev() {
  docker compose --env-file "${DEV_ENV:?请设置私有环境文件路径}" -p character-dev \
    -f deploy/docker-compose.yml -f deploy/docker-compose.cloud.yml \
    -f deploy/docker-compose.character-dev.yml "$@"
}
dev config --quiet &&
  dev build &&
  dev run --rm backend python -m alembic upgrade head &&
  dev up -d --wait
dev ps
```

打开 `http://127.0.0.1:18080/character-library`，注册后添加月社妃预设。展开已发布资料，等待状态变为“处理完成”，再开始聊天并询问她为什么讨厌大海。检查能否展开对应的海风原文。发布新资料后，全新会话默认采用新版。同一角色设定下，选择“延续此会话”默认沿用旧资料，勾选“在新会话中使用最新资料版本”才切换。原会话保持不变。

`dev ps` 只能确认 worker 进程状态。若资料一直等待处理或回复已保存但无法继续发送，检查 `dev logs --tail 80 chat-worker`、Temporal 连接、模型目录和搜索服务。主动消息按会话授权，可用 `CHARACTER_CHAT_PROACTIVE_ENABLED=false` 关闭开发环境的调度。

默认只在应用内送达。需要浏览器提醒时，在 `DEV_ENV` 指向的私有文件中同时设置 `CHARACTER_WEB_PUSH_PRIVATE_KEY`（32 字节 P-256 私有标量，无填充 base64url）和 `CHARACTER_WEB_PUSH_SUBJECT`（`mailto:` 或 HTTPS 联系地址），重新执行 `dev up -d --wait`。基础 Compose 配置会把两项传给 API 和 worker。请保持密钥稳定，换钥后旧浏览器订阅需要重新登记。

若 worker 无法直连推送服务，可在同一私有文件中将 `CHARACTER_WEB_PUSH_PROXY` 设为 worker 可达的 HTTP 或 HTTPS 代理地址，然后执行 `dev up -d --wait chat-worker`。容器内的 `127.0.0.1` 指向容器自身。该配置只用于浏览器推送，不影响模型调用。留空时直连，不读取系统代理。清空该值并重新创建 worker 即可恢复直连。

在浏览器的安全上下文中打开会话，进入“主动联系与消息”，授权主动联系后选择“为此会话开启浏览器提醒”并允许通知。等浏览器连上推送服务后安排一次测试提醒，核对应用内消息和仅显示通用提示的浏览器通知。推送服务接受请求不保证浏览器展示，离线期间的提醒不会在服务商处排队。选择“关闭此浏览器提醒”后，已保存的消息仍应可读。若浏览器拒绝授权或推送服务不可达，可继续使用应用内消息。

运行 `dev down` 停止本套容器并保留数据卷。外部服务及其数据不会随之删除。需要恢复旧版时，使用匹配的代码、凭据和备份，在独立数据库中按第 10 节恢复并核验。避免旧代码直接写入已升级的数据库。

### 4.3 角色知识索引

多粒度角色知识索引是生成产物，不随源码发布。部署前使用与运行时相同的
本地 `paraphrase-multilingual-MiniLM-L12-v2` 模型构建（384 维，不可替换为 BGE-M3）：

```bash
cd "$MULTIPERSONAL_LAB_ROOT/multi-personal-chat"
python backend/scripts/build_character_rag_index.py \
  --embedding-model-path "$MULTIPERSONAL_LAB_ROOT/runtime/models/paraphrase-multilingual-MiniLM-L12-v2"
```

默认输出到
`backend/data/knowledge/tsukiyashiro_kisaki/character_knowledge_index_v3/`。
标准 Compose 和 15GB 显存 Compose 都会将该目录只读挂载为
`/app/character_knowledge_index`，并设置 `CHARACTER_RAG_INDEX_ROOT`。

裸机部署如将索引复制到仓库外，必须在 `backend/.env` 中更新
`CHARACTER_RAG_INDEX_ROOT`。每个索引分区都应同时包含 `documents.jsonl`、
`vectors.npy` 和 `manifest.json`。索引缺失时后端仍可启动，但需要该索引的
角色作品检索会明确失败；聊天检索接口返回 503，不会自动改查通用知识库或改用其他提供方。

### 4.4 文件来源

管理端扫描和导入使用同一个只读文件来源接口，默认读取 `backend/knowledge_bases/`。接口只接收相对键，提供条目元数据、直接子项和文件内容，后续可接入 S3 兼容对象存储。部署当前版本只需准备本地目录。导入后的正文、分块和版本继续由数据库管理，备份文件继续走独立的备份流程。

## 5. 验证源码

```bash
cd "$MULTIPERSONAL_LAB_ROOT/multi-personal-chat"
python -m pytest backend/tests -q
pnpm install --frozen-lockfile
pnpm ts-check
pnpm build
```

## 6. 启动顺序

1. PostgreSQL 和 Redis（按部署选择）。使用角色聊天的后台功能时，准备可达的 Temporal 服务。使用原作资料检索时，准备可达的 OpenSearch 服务。
2. 启动 vLLM，或配置已授权的云端模型。
3. 升级 PostgreSQL，启动 FastAPI。
4. 按需启动独立的角色聊天 worker。
5. 启动 Next.js，按需接入 AstrBot。

vLLM 示例：

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve \
  "$MULTIPERSONAL_LAB_ROOT"/runtime/models/Qwen3-8B-Instruct-AWQ \
  --served-model-name qwen3-8b-instruct-awq \
  --host 127.0.0.1 \
  --port 8001 \
  --quantization awq_marlin \
  --gpu-memory-utilization 0.88 \
  --max-model-len 24576 \
  --max-num-seqs 8 \
  --enable-lora \
  --max-lora-rank 64
```

后端。PostgreSQL 部署先备份数据库，将与运行时一致的 `DATABASE_URL` 或 `PG_*` 注入迁移进程，并为 API 和 worker 设置 `USE_POSTGRESQL=true`。目标 PostgreSQL 需安装 pgvector，由数据库管理员预先启用 `vector` 扩展，或让迁移账号启用扩展。

```bash
cd "$MULTIPERSONAL_LAB_ROOT/multi-personal-chat/backend"
python -m alembic upgrade head
python -m alembic current
python run.py --host 127.0.0.1 --port 8000 --workers 1
```

角色聊天分支的迁移 head 为 `042_auth_token_revocations`。迁移 037 将继承历史的正文与出处转为账号内共享节点，迁移 042 持久化登录吊销。SQLite 本地运行由后端启动时完成相应升级。升级前先备份，并停止旧版 API 和聊天 worker。两种数据库都采用 `BACKEND_WORKERS=1`，因为部分会话锁和 nonce 使用进程内状态。旧 AstrBot 部署仍需让插件和后端使用兼容版本。

生产 PostgreSQL 的 API 和聊天 worker 启动前会检查数据库的 Alembic 版本。未迁移、落后或超前的数据库会拒绝启动。标准 Docker Compose 在首次启动或版本升级时，可在备份后从 `deploy/` 使用当前版本的后端镜像运行迁移：

```bash
docker compose up -d --wait postgres
docker compose build backend
docker compose run --rm --no-deps backend python -m alembic upgrade head
docker compose run --rm --no-deps backend python -m alembic current
```

迁移成功后再按正常流程启动应用。运行迁移的容器使用与 API 相同的 PostgreSQL 配置。

独立角色聊天 worker 在同一代码版本和后端目录运行，与 API 指向同一个数据库：

```bash
python -m workflows.run_chat_worker
```

- Worker 通过 `TEMPORAL_ADDRESS`、`TEMPORAL_NAMESPACE` 和 `TEMPORAL_CHAT_TASK_QUEUE` 连接 Temporal，可按部署配置 TLS 和 API key。
- API 开启 `CHARACTER_CHAT_BACKGROUND_ENABLED` 后，正式回复会生成记忆、关系及摘要的后台处理任务。准备好 worker 后再开启。私人记忆向量、摘要和模型分别配置。
- 原作资料索引由 worker 的 `CHARACTER_SOURCE_INDEXING_ENABLED` 开启。API 和 worker 使用相同的 `CHARACTER_SEARCH_URL`、`CHARACTER_SEARCH_INDEX` 和本地嵌入模型配置。OpenSearch 认证配置可以在两端分别注入。已启用检索的会话绑定有效资料时，索引未就绪或检索失败会停止本轮。先检查索引任务、模型和 OpenSearch，再恢复输入重试。正常无命中或绑定版本已撤销时，仍可在没有该资料的情况下聊天。
- 应用内主动联系由 worker 的 `CHARACTER_CHAT_PROACTIVE_ENABLED` 开启，实际发送仍需要会话授权。浏览器提醒还需向 API 和 worker 注入同一套 VAPID 配置，并通过浏览器的安全上下文访问网页。配置格式见 [浏览器提醒交付记录](../development/MODULE_DELIVERY.md#浏览器提醒)。
- 虚构日常由聊天 worker 使用后端模型配置生成。独立启动时为 worker 配置所选模型和后端运行环境，沿用会话的本地模型限制。生成失败时任务标为失败，不写入剧情、不推送。用户可在会话中选择“重试生成”或“取消安排”。重试仍受会话授权、发送间隔和免打扰时段限制。

#### 关系和摘要的模型配置

关系整理使用 `RELATIONSHIP_LLM_ENABLED`，分段摘要使用 `SUMMARY_LLM_ENABLED`。隔离开发配置默认开启两项。每项分别读取同前缀的四个变量，例如 `SUMMARY_LLM_BASE_URL`、`SUMMARY_LLM_MODEL`、`SUMMARY_LLM_API_KEY`、`SUMMARY_LLM_CONTEXT_WINDOW_TOKENS`。关系整理使用 `RELATIONSHIP_LLM_` 前缀。

四项全空时沿用记忆模型连接与预算。单独配置时必须同时指定 OpenAI 兼容地址和模型名，只向该地址发送本组密钥。密钥留空时不发送认证头。窗口默认 8192 个 token，按实际服务容量调整。设为 0 时使用 2000 字符的输入限制。超时和置信度阈值仍使用记忆任务的通用设置。服务响应需包含 `usage`，其中 `prompt_tokens`、`completion_tokens` 和 `total_tokens` 必须是非负整数，且前两项之和等于总量。

关系服务会收到当前双方发言和关系记录，摘要服务会收到待整理的对话片段。仅使用获授权的服务。仅本地会话会跳过未批准为本地的端点。独立配置的回环地址和 `LOCAL_MODEL_ALLOWED_ORIGINS` 列出的自托管服务直接连接，不使用系统代理。配置不全或调用失败时不会改用其他提供商。后台整理失败不会删除已保存的回复。修正配置后重建 API 和 worker，必要时在会话中重试整理。要回退，清空对应的四项并重建进程。

标准 Docker Compose 可使用 `character-chat` profile 启动同版本的聊天 worker，也可使用上面的独立进程。两种方式均连接到已就绪的 Temporal。资料功能还需运行可从 API 和 worker 访问的 OpenSearch。

**回复已保存，重启后仍在整理**

重启前保留 PostgreSQL 和 Temporal 的持久化数据。重启后，让 API 和 worker 连接原应用数据库，让 worker 连接原 Temporal 命名空间和任务队列。重新登录并打开原会话即可查看已保存的回复，无需重发。

可在应用数据库中只读查看等待整理及可重试的任务数量。下列查询按状态汇总所有会话，不读取聊天正文。记录失败时会话修订号加一，因此可重试任务对应上一修订。

```sql
SELECT j.status, COUNT(*) AS jobs
FROM character_chat_enrichment_jobs j
JOIN character_chat_sessions s ON s.id = j.session_id
WHERE (j.status IN ('pending', 'submitted') AND j.expected_revision = s.revision)
   OR (j.status = 'failed' AND j.expected_revision = s.revision - 1)
GROUP BY j.status;
```

- `pending` 表示应用尚未记录提交成功。启动 worker 后会扫描并派发，若提交回执中途丢失，会使用同一工作流 ID 去重。
- `submitted` 表示 Temporal 已接收任务。检查原命名空间中的工作流 `character-enrichment-{turn_id}-{expected_revision}` 和队列上的 worker。若换成空的 Temporal 实例，worker 不会从 PostgreSQL 自动重建已提交的工作流，当前会话可能一直等待。优先恢复原 Temporal 服务及其数据，避免直接修改任务状态。
- `failed` 表示整理失败。修复服务配置或连接后，在原会话重试整理。确认页面恢复发送，并检查记忆列表是否符合原对话。

- 使用 Compose 时，将配置注入 `deploy/` 下的 Compose 环境。设置容器可到达的 `TEMPORAL_ADDRESS` 与 `CHARACTER_SEARCH_URL`，并按需提供认证。只有服务与容器在同一网络时才使用对应服务名。容器的 `127.0.0.1` 指向容器自身。
- 资料查询与索引分别由 `CHARACTER_CHAT_SOURCES_ENABLED` 和 `CHARACTER_SOURCE_INDEXING_ENABLED` 启用。模型目录位于 Compose 的 `deploy/data/models/`，容器内以只读方式挂载到 `/app/models`。默认使用 CPU，也可以在容器可用的设备范围内显式配置。
- 本地限定会话默认可访问 Compose 内的 vLLM。自托管 OpenSearch 或其他本地模型端点需要将其 origin 显式加入 `LOCAL_MODEL_ALLOWED_ORIGINS`，例如 `http://search.lan:9200`。
- 在 LHM 使用 Compose 前，应确认容器运行时的镜像、卷和日志目录都在 `/home/boot/lhm/` 下。预先核对模型目录与符号链接的实际目标。

迁移成功后，启用可选 worker：

```bash
docker compose --profile character-chat up -d --build --wait
docker compose --profile character-chat logs --tail 80 chat-worker
```

在 Temporal 核对对应任务队列已有聊天 worker，再用测试会话验证后台处理或索引更新。旧版 15G Compose 可继续配合独立启动的 worker 使用。

前端：

```bash
cd "$MULTIPERSONAL_LAB_ROOT/multi-personal-chat"
pnpm build
pnpm start
```

## 7. 健康检查

裸机模式直接检查各进程：

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
curl -fsS http://127.0.0.1:8001/v1/models
curl -fsS http://127.0.0.1:5000/api/health
```

Docker Compose 模式运行：

```bash
bash deploy/verify.sh
```

标准 Compose 只向宿主机发布 Nginx 的 80 端口。验证脚本因此只访问 Nginx 公开入口，不要求发布前端、后端或 vLLM 的内部端口。外部 TLS 或非默认地址可通过 `VERIFY_BASE_URL` 指定。 若 TLS 在外层代理终止，外层代理必须传递 `X-Forwarded-Proto: https`；内层 Nginx 会保留该值，确保 Next.js 的同源/CSRF 判断使用浏览器可见协议。

已有账号时可追加认证链路；管理员还可选择创建并自动删除一个唯一命名的临时知识库：

```bash
VERIFY_BASE_URL=https://chat.example.com VERIFY_USERNAME=operator VERIFY_PASSWORD='<password>' bash deploy/verify.sh
VERIFY_BASE_URL=https://chat.example.com VERIFY_USERNAME=admin VERIFY_PASSWORD='<password>' VERIFY_CREATE_KB=true bash deploy/verify.sh
```

未提供账号时脚本只做无写入的部署就绪检查，不会自动注册或残留测试用户。

真实验收还应覆盖：登录、生成、历史入库、LoRA 扫描/切换、角色知识检索、通用知识库导入/检索、AstrBot 鉴权与幂等、监控指标。

AstrBot 发送成功后调用 `/api/integrations/astrbot/delivery`；首次确认后才提交角色历史、记忆与关系更新。验证发送失败重试、已生成回复复用和重复确认。平台发送成功不代表用户已读，跨平台发送和数据库确认不构成原子事务，不能承诺严格恰好一次。

角色知识检索低置信时，聊天入口会让模型按人物口吻表达不知道，仍标记 `abstained=true`、`answerMode=abstention` 且引用为空。固定弃答是表达生成失败时的兜底；独立证据问答接口有自己的弃答策略。

## 8. SSH 映射

在个人电脑执行：

```bash
ssh -L 5000:127.0.0.1:5000 \
    -L 8000:127.0.0.1:8000 \
    -L 8001:127.0.0.1:8001 \
    -L 6185:127.0.0.1:6185 \
    <lab-user>@<lab-host>
```

浏览器访问 `http://127.0.0.1:5000`，AstrBot 面板访问 `http://127.0.0.1:6185`。
## 9. SQLite 备份与恢复

SQLite 模式下，`BACKUP_DIR` 的相对路径以 `DATABASE_PATH` 所在目录为基准；未配置时默认使用数据库旁的 `backups/`。管理 API 支持列出和创建备份，但运行中的线程可能仍持有旧数据库连接，因此在线恢复会明确返回 `409`，不会伪装成成功。

离线恢复步骤：

```bash
# 1. 停止 FastAPI 和其他所有 SQLite 写入进程，并暂停 AstrBot 转发。
# 2. 执行带完整性检查和旧库安全副本的原子恢复。
python scripts/restore_sqlite_backup.py \
  --backup /path/to/qq_assistant_YYYYMMDD_HHMMSS_full.bak.gz \
  --database /path/to/qq_assistant.db \
  --confirm-backend-stopped
# 3. 重新启动后端并检查 /health、/ready 和历史记录。
```

脚本先解压到数据库同目录的临时文件，执行 `PRAGMA integrity_check`，再保留旧数据库的 `*.safety-<UTC时间>.db` 副本并原子替换。恢复成功并完成业务核验前不要删除安全副本。

恢复旧备份时，脚本会合并目标数据库已保存的会话删除回执，先从待恢复文件清除对应会话及附属记录，再替换目标文件。回执只保存会话 ID。目标库丢失时，可用 `--deletion-records-from /path/to/newer.sqlite` 提供一份较新的数据库快照。应保留含最新回执的快照；缺少回执的历史删除无法从旧备份中推断。未被勾选删除的独立分支与副本仍会保留。

恢复也会合并原作资料撤销回执。回执只存资料版本 ID，即使恢复后的库中没有对应版本，也会保留以供以后恢复时核对。已撤销版本不会回到资料列表、索引任务或检索结果。已保存的出处快照仍随历史回答恢复。目标库丢失时，同一 `--deletion-records-from` 选项可提供较新的撤销记录。

恢复会从备份、当前数据库和 `--deletion-records-from` 提供的快照合并未过期的登录吊销。记录仅包含凭据 ID 和到期时间。如果较新的登录吊销已经丢失，恢复后启用服务前更换 JWT 签名密钥，原有登录需要重新认证。

离线恢复会关闭备份中的主动联系授权，并取消尚未发送的安排。已送达的应用内消息继续作为正式记录，用户可以在恢复后重新授权。

离线恢复也会关闭备份中的角色分享链接，使恢复前的发布预览失效。角色设定、已发布快照和接收方已经创建的独立副本随备份恢复。作者可以重新预览并发布新链接。

SQLite 和 PostgreSQL 的离线恢复都会清除跨角色记忆共享授权。来源会话保存的记忆和接收会话已导入的副本随备份恢复。需要让新会话带入该记忆时，用户须在来源会话重新共享。

如检测到目标 SQLite 文件存在未检查点的 WAL，脚本会中止。需先确保所有写入方停止，再让 SQLite 完成检查点后重试。

## 10. PostgreSQL 备份与离线恢复

定期使用 `pg_dump --format=custom` 生成备份。恢复时保留原数据库与备份，停止 API、聊天 worker 和其他写入方。在独立且名称不同的数据库中用 `pg_restore --exit-on-error` 导入备份，再运行项目的 Alembic 迁移到当前版本。这些操作沿用上面的 PostgreSQL 连接配置，迁移进程连接恢复副本。

通过受保护的环境配置设置 `RESTORE_STAGED_DATABASE_URL` 和 `RESTORE_RECEIPT_DATABASE_URL`。前者指向迁移后的恢复副本，后者指向原数据库或含最新回执的独立数据库。回执连接需要读取会话删除、原作资料撤销和登录吊销表。迁移 040 之前的回执源可以提供资料目录中版本 ID 与撤销状态的列级读取权限。两个数据库需来自同一原服务，回执源应包含直到所有写入方停止时的删除和撤销。如果较新的登录吊销已经丢失，在恢复服务前更换 JWT 签名密钥。

```bash
python scripts/prepare_postgres_restore.py --confirm-writers-stopped
```

脚本在同一事务内合并回执、删除恢复出来的已擦除会话及附属记录，并清理无人引用的历史节点。仍有路径引用的节点、未选中的分支和已送达的应用内消息保留。恢复副本上的主动联系授权关闭，未发送任务取消，浏览器需要重新授权。角色分享链接关闭，旧发布预览失效，作者可以重新预览并发布新链接。若遇到表锁或数据约束错误，事务整体回滚。先核对恢复副本中的删除和保留样本、启动检查及登录，再切换 API 和 worker 的数据库连接。保留原库供回退。
