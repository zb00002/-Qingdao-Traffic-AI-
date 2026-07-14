# ============================================================
# 青岛交通分析系统 — API 服务镜像
# ============================================================

FROM python:3.11-slim

LABEL org.opencontainers.image.title="Qingdao Traffic Analysis API"
LABEL org.opencontainers.image.description="交通数据采集、拥堵预测、路线推荐 — Dify 工作流后端"
LABEL org.opencontainers.image.version="3.0"

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 复制项目文件
COPY . .

# 创建数据目录
RUN mkdir -p data/traffic_raw data/road_network data/congestion data/od_matrix output/models output/checkpoints

# 环境变量
ENV PYTHONUNBUFFERED=1
ENV AMAP_API_KEY=""

# 暴露端口
EXPOSE 8120

# 默认启动 API 服务
CMD ["python", "dify_adapter_8120.py"]
