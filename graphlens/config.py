"""
graphlens/config.py

Manages GraphLens configuration stored at ~/.graphlens/config.json

Handles:
  - First-time setup wizard
  - Config read / write / reset
  - Per-project index metadata (stored alongside global config)
"""

import json
import os
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict


# ── Paths ─────────────────────────────────────────────────────────────────────

CONFIG_DIR  = Path.home() / ".graphlens"
CONFIG_FILE = CONFIG_DIR / "config.json"
INDEX_DIR   = CONFIG_DIR / "indexes"     # one ChromaDB per project


# ── Config schema ─────────────────────────────────────────────────────────────

@dataclass
class GraphLensConfig:
    gemini_api_key:  str  = ""
    analysis_depth:  int  = 5
    rag_top_k:       int  = 8
    agent_max_steps: int  = 3
    model_name:      str  = "gemini-1.5-flash"
    embed_model:     str  = "gemini-embedding-exp-03-07"
    batch_size:      int  = 10
    version:         str  = "0.1.0"


# ── Public API ────────────────────────────────────────────────────────────────

def config_exists() -> bool:
    return CONFIG_FILE.exists()


def load_config() -> GraphLensConfig:
    """Load config from disk. Returns defaults if file missing."""
    if not CONFIG_FILE.exists():
        return GraphLensConfig()
    try:
        data = json.loads(CONFIG_FILE.read_text())
        cfg  = GraphLensConfig()
        for key, val in data.items():
            if hasattr(cfg, key):
                setattr(cfg, key, val)
        return cfg
    except Exception:
        return GraphLensConfig()


def save_config(cfg: GraphLensConfig) -> None:
    """Save config to ~/.graphlens/config.json"""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(asdict(cfg), indent=2))


def reset_config() -> None:
    """Delete the config file."""
    if CONFIG_FILE.exists():
        CONFIG_FILE.unlink()


def get_index_dir(project_path: str | Path) -> str:
    """
    Returns a stable ChromaDB directory for a given project path.
    Each project gets its own isolated vector store.
    Uses a short hash of the absolute path so names stay filesystem-safe.
    """
    abs_path = str(Path(project_path).resolve())
    path_hash = hashlib.md5(abs_path.encode()).hexdigest()[:8]
    project_name = Path(project_path).resolve().name
    index_name = f"{project_name}_{path_hash}"
    index_path = INDEX_DIR / index_name
    index_path.mkdir(parents=True, exist_ok=True)
    return str(index_path)


def get_index_meta_file(project_path: str | Path) -> Path:
    """Returns path to the index metadata JSON for a project."""
    index_dir = Path(get_index_dir(project_path))
    return index_dir / "meta.json"


def save_index_meta(project_path: str | Path, meta: dict) -> None:
    """Save index metadata (function count, file count, timestamp)."""
    meta_file = get_index_meta_file(project_path)
    meta_file.write_text(json.dumps(meta, indent=2))


def load_index_meta(project_path: str | Path) -> dict | None:
    """Load index metadata, or None if not indexed yet."""
    meta_file = get_index_meta_file(project_path)
    if not meta_file.exists():
        return None
    try:
        return json.loads(meta_file.read_text())
    except Exception:
        return None
