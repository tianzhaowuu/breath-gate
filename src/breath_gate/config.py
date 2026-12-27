"""One source of experiment settings and provenance."""

import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Config = dict[str, Any]


def read_config(path: Path = Path("configs/study.toml")) -> Config:
    with path.open("rb") as f:
        config = tomllib.load(f)
    if "extends" in config:
        base = read_config(path.parent / config.pop("extends"))
        for section, values in config.items():
            base[section].update(values)
        return base
    return config


def fingerprint(config: Config) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


@dataclass(frozen=True)
class Run:
    cfg: Config
    root: Path
    db: Path
    synthetic: bool

    @property
    def key(self) -> str:
        return fingerprint({"synthetic": self.synthetic, **self.cfg})

    def require(self, name: str) -> Config:
        result = read_json(self.root / f"{name}.json")
        if result["key"] != self.key:
            raise ValueError(f"{name}: configuration changed, use a fresh work directory")
        return result

    def save(self, name: str, **fields: Any) -> None:
        write_json(self.root / f"{name}.json", {"key": self.key, **fields})
