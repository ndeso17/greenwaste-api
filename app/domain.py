"""Shared domain vocabulary for waste categories."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class WasteCategory(StrEnum):
    KACA = "Kaca"
    KARDUS = "Kardus"
    KERTAS = "Kertas"
    LOGAM = "Logam"
    ORGANIK = "Organik"
    PLASTIK = "Plastik"


@dataclass(frozen=True)
class CategoryMeta:
    category: WasteCategory
    english_name: str
    color: str
    servo_target_angle: int


CATEGORY_METADATA: dict[WasteCategory, CategoryMeta] = {
    WasteCategory.KACA: CategoryMeta(WasteCategory.KACA, "Glass", "#06b6d4", -60),
    WasteCategory.KARDUS: CategoryMeta(WasteCategory.KARDUS, "Cardboard", "#d97706", -35),
    WasteCategory.KERTAS: CategoryMeta(WasteCategory.KERTAS, "Paper", "#0ea5e9", -10),
    WasteCategory.LOGAM: CategoryMeta(WasteCategory.LOGAM, "Metal", "#64748b", 15),
    WasteCategory.ORGANIK: CategoryMeta(WasteCategory.ORGANIK, "Organic", "#10b981", 40),
    WasteCategory.PLASTIK: CategoryMeta(WasteCategory.PLASTIK, "Plastic", "#f59e0b", 65),
}

CATEGORY_ORDER: tuple[WasteCategory, ...] = tuple(CATEGORY_METADATA.keys())
