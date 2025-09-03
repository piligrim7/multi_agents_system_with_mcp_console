# server_files.py
from pathlib import Path
from pydantic import BaseModel, Field, validator
from mcp.server.fastmcp import FastMCP

BASE_DIR = Path("./data").resolve()
BASE_DIR.mkdir(exist_ok=True)

mcp = FastMCP(name="FileServer")

class FilePath(BaseModel):
    path: str = Field(..., description="Путь к файлу относительно ./data")

    @validator("path")
    def check_path(cls, v):
        p = (BASE_DIR / v).resolve()
        if not str(p).startswith(str(BASE_DIR)):
            raise ValueError("Доступ к файлам вне ./data запрещён")
        return str(p)

class FileContent(FilePath):
    content: str = Field(..., description="Содержимое файла")

@mcp.tool(
    name="read_file",
    description="Прочитать содержимое файла по относительному пути внутри ./data"
)
def read_file(path: str) -> str:
    p = Path(FilePath(path=path).path)
    if not p.exists():
        raise FileNotFoundError(f"Файл {p} не найден")
    return p.read_text(encoding="utf-8")

@mcp.tool(
    name="write_file",
    description="Записать содержимое в файл по относительному пути внутри ./data (создаст файл, если его нет)"
)
def write_file(path: str, content: str) -> str:
    data = FileContent(path=path, content=content)
    p = Path(data.path)
    p.write_text(data.content, encoding="utf-8")
    return f"Файл {p} успешно записан"

if __name__ == "__main__":
    mcp.run(transport="stdio")
