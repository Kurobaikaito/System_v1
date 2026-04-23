# System_v1 配置与运行说明

本文档基于当前仓库代码整理，目标是说明如何在本机配置并运行该系统。

## 1. 项目结构概览

当前项目是一个前后端分离的卵巢超声影像分析系统。

- `backend/`
  - Flask 后端服务
  - SegFormer 分割模型推理
  - 卵巢/卵泡测量
  - PostgreSQL 历史记录存储
  - 通义千问 AI 报告生成
- `frontend/`
  - Vue 3 前端页面
  - 登录、报告列表、详情页
  - 调用后端 `http://localhost:5001/api`

## 2. 运行前需要准备什么

### 2.1 操作系统和基础软件

建议准备以下环境：

- Windows 10/11
- Python 3.9 到 3.11
- PostgreSQL 14+
- Node.js 18+ 与 npm
- 可选：NVIDIA GPU + CUDA（如果希望加速推理）

## 3. 后端配置

### 3.1 创建 Python 虚拟环境

建议在项目根目录执行：

```powershell
cd D:\syetem_2\CD_2026\System_v1
python -m venv .venv
.\.venv\Scripts\activate
```

### 3.2 安装 Python 依赖

当前仓库没有 `requirements.txt`，需要按代码中的实际依赖手动安装：

```powershell
pip install flask flask-cors numpy pillow opencv-python scikit-image psycopg2-binary openai
pip install torch torchvision torchaudio
```

说明：

- `torch` 的安装方式可能因你的 CUDA 版本不同而不同。
- 如果你使用 CPU 推理，可以安装 CPU 版本的 PyTorch。

### 3.3 模型权重文件

后端默认读取的模型文件是：

- `backend/model_data/M4.pth`

你必须确认该文件存在。当前仓库中没有看到 `model_data` 目录，因此通常需要你自行补充：

```text
backend/
  model_data/
    M4.pth
```

如果你的模型文件路径不同，需要修改 `backend/config.py` 中的 `MODEL_PATH`。

### 3.4 CUDA 配置

如果你的电脑没有可用的 NVIDIA GPU，建议在 `backend/config.py` 中把：

```python
CUDA = True
```

改成：

```python
CUDA = False
```

否则可能出现 CUDA 初始化失败、推理异常或速度不稳定的问题。

## 4. 数据库配置

### 4.1 PostgreSQL 默认配置

后端当前默认数据库配置在 `backend/config.py` 中：

```python
DB_CONFIG = {
    "dbname": "ultrasound_db",
    "user": "postgres",
    "password": "123456",
    "host": "localhost",
    "port": "5432"
}
```

你需要根据你本机 PostgreSQL 的真实账号密码修改这些内容。

### 4.2 创建数据库

先进入 PostgreSQL，创建数据库：

```sql
CREATE DATABASE ultrasound_db;
```

### 4.3 初始化数据表

当前仓库提供了建表脚本：

- `backend/data.sql`

执行方式示例：

```powershell
psql -U postgres -d ultrasound_db -f backend\data.sql
```

### 4.4 补充缺失字段

注意：当前 `backend/app.py` 在写入历史记录时会使用 `ai_report` 字段，但 `backend/data.sql` 中的 `measurement_records` 表定义没有这一列。

因此你还需要额外执行：

```sql
ALTER TABLE measurement_records
ADD COLUMN IF NOT EXISTS ai_report JSON;
```

否则上传影像后，保存记录时可能报数据库字段不存在。

## 5. AI 报告配置

### 5.1 DashScope API Key

AI 报告功能依赖阿里云通义千问兼容接口，需要环境变量：

- `DASHSCOPE_API_KEY`

建议使用环境变量而不是把 key 写进代码中。

PowerShell 示例：

```powershell
$env:DASHSCOPE_API_KEY="你的真实API_KEY"
```

如果你只想先验证分割和测量，不使用 AI 报告，这一步可以暂时不做，但相关接口可能不可用。

## 6. 启动后端

后端入口文件不在项目根目录，而在 `backend/app.py`。

正确启动方式：

```powershell
cd D:\syetem_2\CD_2026\System_v1\backend
python app.py
```

或者在项目根目录执行：

```powershell
python backend\app.py
```

启动成功后通常会看到：

```text
 * Running on http://127.0.0.1:5001
```

这表示后端 API 已经运行在本机 `5001` 端口。

## 7. 如何验证后端是否可用

可以优先验证以下几个接口：

- `POST /api/register`
- `POST /api/login`
- `GET /api/history`
- `POST /api/segment`
- `POST /api/video/convert`
- `POST /api/video/analyze`

建议验证顺序：

1. 先注册
2. 再登录
3. 再上传单张图片测试分割
4. 最后测试视频分析和 AI 报告

如果 `register/login` 失败，通常是数据库没配好。

如果 `segment` 失败，通常是模型文件或 PyTorch 环境没配好。

## 8. 前端配置

### 8.1 当前仓库的实际情况

根据当前仓库内容，`frontend/` 下有 Vue 页面代码，但缺少一些典型前端工程文件，例如：

- `package.json`
- `vite.config.js` 或 `vite.config.ts`
- `public/static/background.jpg`
- `public/static/logo.jpg`

因此，当前仓库里的前端代码很可能不能直接 `npm install` 然后启动。

### 8.2 前端实际依赖

从代码来看，前端至少依赖：

- `vue`
- `vue-router`
- `axios`
- `element-plus`
- `@element-plus/icons-vue`
- `echarts`

### 8.3 如果你有完整前端工程文件

如果你手上有完整的前端工程文件，需要在 `frontend/` 目录执行：

```powershell
cd D:\syetem_2\CD_2026\System_v1\frontend
npm install
npm run dev
```

### 8.4 前端访问的后端地址

前端代码中后端地址目前写死为：

- `http://localhost:5001/api`
- `http://localhost:5001`

因此启动前端前，请先确保后端已经在 `5001` 端口运行。

## 9. 系统使用流程

在前后端都准备好后，典型使用流程如下：

1. 打开前端页面
2. 注册医生账号
3. 登录系统
4. 在报告列表页设置：
   - 患者年龄
   - 标定参数 `pixels_per_cm`
5. 上传图片或视频
6. 等待系统完成：
   - 分割
   - 卵巢/卵泡测量
   - 历史记录保存
   - 可选 AI 报告生成
7. 在详情页查看：
   - 融合图
   - 分割结果
   - 卵泡统计
   - 视频关键帧
   - AI 报告

## 10. 常见问题

### 10.1 `can't open file '...app.py'`

原因：你在项目根目录执行了 `python app.py`，但入口实际在 `backend/app.py`。

正确方式：

```powershell
cd backend
python app.py
```

### 10.2 服务启动成功，但登录失败

大概率是 PostgreSQL 没启动、库没创建、账号密码不对，或表结构不完整。

### 10.3 服务启动成功，但上传图片时报模型错误

大概率是：

- `backend/model_data/M4.pth` 不存在
- PyTorch 安装不正确
- CUDA 配置与本机环境不匹配

### 10.4 前端跑不起来

当前仓库前端工程文件不完整。需要你补回原始 `package.json`、Vite 配置和静态资源，或者重新创建一个 Vite 工程后再把 `src/` 页面挂进去。

## 11. 建议的最小运行方案

如果你现在的目标只是先把核心功能跑通，建议按这个顺序来：

1. 配好 Python 环境
2. 配好 PostgreSQL
3. 准备 `M4.pth`
4. 启动 `backend/app.py`
5. 用 Postman 或 Apifox 测试后端接口
6. 确认后端可用后，再补前端工程文件

## 12. 当前仓库与完整运行之间的差距总结

当前仓库代码主体是完整的，但要想真正跑通整个系统，至少还需要确认以下内容：

- 分割模型权重 `backend/model_data/M4.pth`
- PostgreSQL 数据库可连接
- `measurement_records.ai_report` 字段已补充
- DashScope API Key 已配置
- 前端工程文件和静态资源已补齐

如果以上内容全部就绪，后端可以先运行；前端则需要在补齐缺失工程文件后再运行。
