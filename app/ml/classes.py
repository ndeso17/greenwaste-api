"""Class contract loading and category mapping.

The detector ONNX file embeds class names in its metadata, while the classifier
has no labels.  ``config/classes.json`` is the single place to map model class
names to the six categories used by the GreenWaste dashboard.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from app.domain import WasteCategory

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClassSpec:
    index: int
    name: str
    category: WasteCategory
    english_name: str


class ClassCatalog:
    def __init__(
        self,
        specs: list[ClassSpec],
        classifier_specs: list[ClassSpec] | None = None,
    ) -> None:
        if not specs:
            raise ValueError("Class catalog must not be empty")
        self._specs = sorted(specs, key=lambda item: item.index)
        self._by_index = {item.index: item for item in self._specs}
        self._by_name = {item.name.lower(): item for item in self._specs}
        self._classifier_specs = sorted(
            classifier_specs or self._specs, key=lambda item: item.index
        )

    @classmethod
    def load(cls, path: Path) -> ClassCatalog:
        payload = json.loads(path.read_text(encoding="utf-8"))
        specs: list[ClassSpec] = []
        for item in payload.get("classes", []):
            specs.append(
                ClassSpec(
                    index=int(item["index"]),
                    name=str(item["name"]).strip(),
                    category=WasteCategory(item["category"]),
                    english_name=str(item.get("english_name") or item["name"]).strip(),
                )
            )

        indices = [spec.index for spec in specs]
        if len(indices) != len(set(indices)):
            raise ValueError("Duplicate class index in class catalog")
        names = [spec.name.lower() for spec in specs]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate class name in class catalog")

        catalog = cls(specs)

        # Optional separate order for the classifier. Its ONNX graph has no
        # labels, so this list is the authoritative order for its logits.
        classifier_names = payload.get("classifier_classes")
        if classifier_names:
            classifier_specs = [
                catalog.resolve(str(name), index) for index, name in enumerate(classifier_names)
            ]
            catalog._classifier_specs = sorted(classifier_specs, key=lambda item: item.index)
        return catalog

    @property
    def specs(self) -> list[ClassSpec]:
        return list(self._specs)

    @property
    def classifier_specs(self) -> list[ClassSpec]:
        return list(self._classifier_specs)

    def __len__(self) -> int:
        return len(self._specs)

    def by_index(self, index: int) -> ClassSpec | None:
        return self._by_index.get(index)

    def by_name(self, name: str) -> ClassSpec | None:
        return self._by_name.get(name.lower())

    def resolve(self, name: str, index: int | None = None) -> ClassSpec:
        spec = self.by_name(name) or self.by_index(index if index is not None else -1)
        if spec is not None:
            return spec

        logger.warning("Unknown model class %r (index=%s); falling back to Organik", name, index)
        return ClassSpec(
            index=index if index is not None else -1,
            name=name,
            category=WasteCategory.ORGANIK,
            english_name=name.replace("_", " ").title(),
        )


def load_class_catalog(path: Path) -> ClassCatalog:
    if not path.exists():
        raise FileNotFoundError(f"Class catalog not found: {path}")
    return ClassCatalog.load(path)
