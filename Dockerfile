# 钢贸智能客服 RAG 系统
FROM python:3.11-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖（用于 sentence-transformers）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY . .

# 创建必要的目录
RUN mkdir -p chroma_data logs

# 环境变量
ENV PYTHONUNBUFFERED=1
ENV TOKENIZERS_PARALLELISM=false

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["python", "main.py"]
