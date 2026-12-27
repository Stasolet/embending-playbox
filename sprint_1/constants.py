import os
from pathlib import Path

import yaml

from configs import Creds

CREDS_FILE = Path(__file__).parent / "creds.yaml"

_raw: dict = yaml.safe_load(CREDS_FILE.read_text(encoding="utf-8"))


def _resolve_key(value: str | None) -> str | None:
    """Раскрыть значение api_key: env:ИМЯ берёт из окружения, file:путь читает файл (абсолютный путь или от cwd исполняемого файла), иначе это литерал."""
    if value is None:
        return None
    if value.startswith("env:"):
        var = value[len("env:"):]
        try:
            return os.environ[var]
        except KeyError:
            raise ValueError(f"Переменная окружения {var} не задана") from None
    if value.startswith("file:"):
        path = Path(value[len("file:"):])
        return path.read_text(encoding="utf-8").strip()
    return value


def resolve_creds(name: str) -> Creds:
    """Возвращает креды модели по имени из creds.yaml с раскрытым api_key."""
    if name not in _raw:
        raise KeyError(f"Кредов '{name}' нет в {CREDS_FILE.name}; есть: {sorted(_raw)}")
    data = dict(_raw[name])
    data["api_key"] = _resolve_key(data["api_key"])
    return Creds(**data)
