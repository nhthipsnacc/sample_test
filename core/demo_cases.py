import json
import os
from typing import Dict, List, Optional

from core.config_loader import BASE_DIR

DEMO_DIR = os.path.join(BASE_DIR, "data", "demo_cases")
MANIFEST_PATH = os.path.join(DEMO_DIR, "manifest.json")


def list_demo_cases() -> List[Dict]:
    if not os.path.exists(MANIFEST_PATH):
        return []
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            cases = json.load(f)
        valid = []
        for c in cases:
            img_abs = os.path.join(DEMO_DIR, c.get("image_file", ""))
            if os.path.exists(img_abs):
                c["image_abs_path"] = img_abs
                valid.append(c)
        return valid
    except Exception as e:
        print(f"[Demo] Lỗi đọc manifest.json: {e}")
        return []


def get_demo_case(case_id: str) -> Optional[Dict]:
    for c in list_demo_cases():
        if c.get("id") == case_id:
            return c
    return None

