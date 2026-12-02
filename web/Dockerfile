FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 构建上下文是 ./web：把包内容放到 /app/web 下，
# 使 `uvicorn web.app:app` 与 app.py 内的相对导入（from .evaluation ...）成立；
# 静态目录按 __file__ 定位为 /app/web/static。
COPY . ./web/

EXPOSE 8080
CMD ["uvicorn", "web.app:app", "--host", "0.0.0.0", "--port", "8080"]
