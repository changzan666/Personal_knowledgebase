import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _project_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


DEFAULT_DB_PATH = _project_path("CHROMA_DB_PATH", PROJECT_ROOT / "chroma_db")
DEFAULT_MODEL = str(
    _project_path(
        "CHROMA_EMBEDDING_MODEL",
        PROJECT_ROOT / "models" / "Qwen3-Embedding-0.6B",
    )
)
