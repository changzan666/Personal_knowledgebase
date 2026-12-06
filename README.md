# 家用知识库

一个基于 Flask、ChromaDB 和语义向量检索的本地知识库。支持文本问答、文件导入、图片内容分析，以及浏览和管理已保存的知识条目。

## 项目结构

```text
.
├── knowledge_base/
│   ├── app.py
│   ├── chroma_store.py
│   ├── config.py
│   ├── semantic_chunker.py
│   └── templates/
│       ├── index.html
│       └── knowledge.html
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
└── run.py
```

## 本地运行

需要 Python 3.10 或更新版本。Windows PowerShell 示例：

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

所有本机配置都集中在项目根目录的 `.env`：填入所用服务商的 API Key，并将 `CHROMA_EMBEDDING_MODEL` 指向本机已下载的 embedding 模型目录。`.env.example` 是可复制的模板；路径因电脑而异。模型权重和 `.env` 不会包含在 GitHub 仓库中。

启动服务：

```powershell
python run.py
```

然后打开 <http://127.0.0.1:8000>。扫描图片 OCR 需要另外安装 Tesseract，并设置 `TESSERACT_CMD`（或确保 `tesseract` 已加入 PATH）。

## 上传到 GitHub

1. 在 GitHub 新建一个空仓库；不要添加 README、许可证或 `.gitignore`，因为本项目已提供这些文件。
2. 在项目目录检查 `git status`，确认没有 `.env`、API Key、`chroma_db`、模型权重或私人知识数据。
3. 在 PowerShell 中执行：

   ```powershell
   git init
   git add .
   git status
   git commit -m "Initial project structure"
   git branch -M main
   git remote add origin https://github.com/<你的用户名>/<仓库名>.git
   git push -u origin main
   ```

4. 如果 Git 提示尚未设置身份，按提示配置 `user.name` 和 `user.email`，再重新提交。

如果仓库已存在或已配置 `origin`，不要重复执行 `git init` 或 `git remote add origin`；先用 `git remote -v` 检查远程地址。提交前务必再次检查 `git status` 和暂存文件。

> 不要把 API Key、`.env`、ChromaDB 数据库、embedding 模型权重或个人知识内容推送到 GitHub。若凭据曾经提交过，即使删除文件也仍可能留在 Git 历史中；应先在服务商控制台撤销/轮换密钥，再清理 Git 历史。
