import os
import yaml
from copy import deepcopy

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")
REGISTRY_PATH = os.path.join(BASE_DIR, "model", "registry.yaml")

_CONFIG_CACHE = None
_REGISTRY_CACHE = None


def load_config(reload: bool = False) -> dict:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None or reload:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            _CONFIG_CACHE = yaml.safe_load(f) or {}
    return deepcopy(_CONFIG_CACHE)


def load_registry(reload: bool = False) -> dict:
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None or reload:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            _REGISTRY_CACHE = yaml.safe_load(f) or {}
    return deepcopy(_REGISTRY_CACHE)


def save_registry(registry_data: dict) -> None:
    global _REGISTRY_CACHE
    os.makedirs(os.path.dirname(REGISTRY_PATH), exist_ok=True)
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(registry_data, f, allow_unicode=True, sort_keys=False)
    _REGISTRY_CACHE = deepcopy(registry_data)


def get_class_info(class_id: int) -> dict:
    cfg = load_config()
    classes = cfg.get("classes", {})
    info = classes.get(int(class_id)) or classes.get(str(class_id))
    if info:
        return info
    return {
        "name": f"Class_{class_id}",
        "name_vi": f"Bất thường #{class_id}",
        "severity": 1,
        "severity_label": "Lưu ý lâm sàng",
        "default_threshold": 0.25,
        "clinical_note": "",
    }


def get_all_classes() -> dict:
    cfg = load_config()
    raw = cfg.get("classes", {})
    return {int(k): v for k, v in raw.items()}

