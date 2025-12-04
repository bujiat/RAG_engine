# 部署文档

## 1. 部署前准备

### 1.1 系统要求

- **操作系统**：Linux / macOS / Windows
- **Python**：3.8 或更高版本
- **内存**：建议 4GB 以上（取决于文档数量）
- **磁盘空间**：建议 10GB 以上（用于存储向量和模型）

### 1.2 依赖安装

确保已安装所有依赖：

```bash
pip install -r requirements.txt
```

---

## 2. 本地部署

### 2.1 配置

#### 步骤1：配置环境变量

创建 `.env` 文件：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
GOOGLE_API_KEY=your_google_api_key
GOOGLE_CX=your_google_cx
```

#### 步骤2：修改配置文件

编辑 `config.yaml`：

```yaml
embedding_model: BAAI/bge-large-en-v1.5
storage:
  backend: chroma
  chroma_path: ./vector_store
llm:
  provider: deepseek
  api_key: ""  # 从环境变量读取
```

### 2.2 导入文档

```bash
python -m rag_engine.cli ingest docs/your_document.pdf
```

### 2.3 启动 API 服务

```bash
uvicorn rag_engine.api:app --host 0.0.0.0 --port 8000
```

访问：`http://localhost:8000/docs`

---

## 3. Docker 部署

### 3.1 创建 Dockerfile

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# 安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制代码
COPY rag_engine/ ./rag_engine/
COPY config.yaml .
COPY pyproject.toml .

# 设置环境变量
ENV PYTHONPATH=/app

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["uvicorn", "rag_engine.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 3.2 创建 docker-compose.yml

```yaml
version: '3.8'

services:
  rag-engine:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./vector_store:/app/vector_store
      - ./docs:/app/docs
      - ./.env:/app/.env
    environment:
      - DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}
      - GOOGLE_API_KEY=${GOOGLE_API_KEY}
      - GOOGLE_CX=${GOOGLE_CX}
```

### 3.3 构建和运行

```bash
# 构建镜像
docker-compose build

# 启动服务
docker-compose up -d

# 查看日志
docker-compose logs -f
```

---

## 4. 云端部署

### 4.1 AWS EC2

#### 步骤1：创建 EC2 实例

- 选择 Ubuntu 22.04 LTS
- 实例类型：t3.medium 或更高
- 存储：至少 20GB

#### 步骤2：安装依赖

```bash
# 更新系统
sudo apt update
sudo apt upgrade -y

# 安装 Python
sudo apt install python3.10 python3-pip python3-venv -y

# 克隆项目
git clone <repository-url>
cd rag_engine

# 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

#### 步骤3：配置服务

创建 systemd 服务文件 `/etc/systemd/system/rag-engine.service`：

```ini
[Unit]
Description=RAG Engine API
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/rag_engine
Environment="PATH=/home/ubuntu/rag_engine/.venv/bin"
ExecStart=/home/ubuntu/rag_engine/.venv/bin/uvicorn rag_engine.api:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```

#### 步骤4：启动服务

```bash
sudo systemctl daemon-reload
sudo systemctl enable rag-engine
sudo systemctl start rag-engine
sudo systemctl status rag-engine
```

### 4.2 Google Cloud Platform

#### 步骤1：创建 Cloud Run 服务

```bash
gcloud run deploy rag-engine \
  --source . \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --set-env-vars DEEPSEEK_API_KEY=your_key
```

### 4.3 Azure

#### 使用 Azure Container Instances

```bash
az container create \
  --resource-group myResourceGroup \
  --name rag-engine \
  --image myregistry.azurecr.io/rag-engine:latest \
  --dns-name-label rag-engine \
  --ports 8000 \
  --environment-variables DEEPSEEK_API_KEY=your_key
```

---

## 5. 生产环境配置

### 5.1 性能优化

#### 使用 Gunicorn

```bash
pip install gunicorn

# 启动多个worker
gunicorn rag_engine.api:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000
```

#### 使用 Nginx 反向代理

创建 `/etc/nginx/sites-available/rag-engine`：

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### 5.2 安全配置

#### 使用 HTTPS

```bash
# 安装 certbot
sudo apt install certbot python3-certbot-nginx

# 获取证书
sudo certbot --nginx -d your-domain.com
```

#### API 认证

添加 API Key 认证：

```python
from fastapi import Header, HTTPException

API_KEY = "your-api-key"

@app.post("/query")
def query(payload: QueryRequest, api_key: str = Header(...)):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    ...
```

### 5.3 监控和日志

#### 使用日志

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('rag_engine.log'),
        logging.StreamHandler()
    ]
)
```

#### 使用 Prometheus 监控

```bash
pip install prometheus-fastapi-instrumentator
```

---

## 6. 备份和恢复

### 6.1 备份向量库

```bash
# 备份向量存储目录
tar -czf vector_store_backup.tar.gz vector_store/

# 备份版本数据库
cp version_db.json version_db_backup.json
```

### 6.2 恢复

```bash
# 恢复向量存储
tar -xzf vector_store_backup.tar.gz

# 恢复版本数据库
cp version_db_backup.json version_db.json
```

---

## 7. 故障排查

### 7.1 服务无法启动

- 检查端口是否被占用：`lsof -i :8000`
- 检查日志：`journalctl -u rag-engine -n 50`
- 检查配置文件是否正确

### 7.2 内存不足

- 减少 worker 数量
- 使用更小的嵌入模型
- 增加服务器内存

### 7.3 API 响应慢

- 检查向量库大小
- 优化查询参数（减少 top_k）
- 使用缓存

---

## 8. 扩展部署

### 8.1 水平扩展

使用负载均衡器分发请求到多个实例：

```
                    ┌─────────────┐
                    │ Load        │
                    │ Balancer    │
                    └──────┬──────┘
                           │
          ┌────────────────┼────────────────┐
          │                │                │
    ┌─────▼─────┐   ┌─────▼─────┐   ┌─────▼─────┐
    │ Instance  │   │ Instance  │   │ Instance  │
    │     1     │   │     2     │   │     3     │
    └───────────┘   └───────────┘   └───────────┘
```

### 8.2 数据库分离

将向量数据库独立部署：

- ChromaDB 可以独立部署
- 使用共享存储（NFS、S3等）
- 使用远程向量数据库（Pinecone、Weaviate Cloud）

