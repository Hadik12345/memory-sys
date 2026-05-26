from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from .schemas import EntityExtractionResult

TARGET_LABELS = {"PERSON", "ORG", "DATE", "GPE", "CARDINAL", "EVENT", "PRODUCT"}


@lru_cache(maxsize=1)
def _load_spacy_model() -> Any | None:
    try:
        import spacy

        return spacy.load("en_core_web_sm")
    except Exception:
        return None


class SpacyEntityExtractor:
    """spaCy-backed entity extraction with regex fallbacks for degraded installs."""

    NAME_RE = re.compile(
        r"\bmy name is\s+([A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*){0,4}?)(?=\s+(?:and|but|who|that)\b|[,.!?]|$)",
        re.I,
    )
    NAME_ALT_RE = re.compile(
        r"\b(?:i'm|i am|people call me)\s+([A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*){0,4}?)(?=\s+(?:and|but|who|that)\b|[,.!?]|$)",
        re.I,
    )
    CLASS_RE = re.compile(r"\bi am in\s+(?:class|grade)\s+(\d{1,2})\b", re.I)
    FAVORITE_RE = re.compile(r"\bmy favorite\s+([a-z][a-z\s-]{1,40})\s+is\s+([A-Za-z0-9+#.' -]{1,80})\b", re.I)
    ORG_RE = re.compile(r"\b(?:mentor|work at|work for|study at|joined)\s+([A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,5})\b")
    
    # New patterns for Task 1 Identity Facts
    LIVE_RE = re.compile(r"\bi live in\s+([A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*){0,3})\b", re.I)
    ROLE_RE = re.compile(r"\bi am a\s+([A-Za-z0-9_.-]{2,30})\b", re.I)
    STUDY_RE = re.compile(r"\bi study at\s+([A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,5})\b", re.I)
    WORK_RE = re.compile(r"\bi work (?:at|for)\s+([A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,5})\b", re.I)

    def extract(self, text: str) -> EntityExtractionResult:
        entities = self._extract_spacy(text)
        facts = self._structured_facts(text, entities)
        
        identity_key = None
        structured_data = {}
        
        # 1. Parse Name
        name_match = self.NAME_RE.search(text) or self.NAME_ALT_RE.search(text)
        if name_match:
            identity_key = "person.name"
            full_name = self._normalize_value(name_match.group(1))
            parts = full_name.split()
            if len(parts) == 1:
                structured_data = {"first": parts[0], "last": "", "full": parts[0]}
            elif len(parts) > 1:
                structured_data = {"first": parts[0], "last": " ".join(parts[1:]), "full": full_name}
        
        # 2. Location
        elif self.LIVE_RE.search(text):
            live_match = self.LIVE_RE.search(text)
            if live_match:
                identity_key = "person.location"
                loc = self._normalize_value(live_match.group(1))
                structured_data = {"city": loc, "full": loc}
                
        # 3. School
        elif self.STUDY_RE.search(text):
            study_match = self.STUDY_RE.search(text)
            if study_match:
                identity_key = "person.school"
                sch = self._normalize_value(study_match.group(1))
                structured_data = {"school": sch, "full": sch}
                
        # 4. Grade
        elif self.CLASS_RE.search(text):
            class_match = self.CLASS_RE.search(text)
            if class_match:
                identity_key = "person.grade"
                grd = class_match.group(1)
                structured_data = {"grade": grd, "full": f"Class {grd}"}
                
        # 5. Role
        elif self.ROLE_RE.search(text):
            role_match = self.ROLE_RE.search(text)
            if role_match:
                identity_key = "person.role"
                role_val = self._normalize_value(role_match.group(1))
                structured_data = {"role": role_val, "full": role_val}
                
        # 6. Organization
        elif self.WORK_RE.search(text):
            work_match = self.WORK_RE.search(text)
            if work_match:
                identity_key = "person.organization"
                org_val = self._normalize_value(work_match.group(1))
                structured_data = {"organization": org_val, "full": org_val}

        if entities:
            confidence = 0.88
            source = "spacy"
        elif facts:
            confidence = 0.72
            source = "regex"
        else:
            confidence = 0.35
            source = "none"
            
        return EntityExtractionResult(
            entities=entities, 
            structured_facts=facts, 
            confidence=confidence, 
            source=source,
            identity_key=identity_key,
            structured_data=structured_data
        )

    def _extract_spacy(self, text: str) -> list[dict[str, str]]:
        nlp = _load_spacy_model()
        if nlp is None:
            return self._extract_regex_entities(text)
        doc = nlp(text)
        seen: set[tuple[str, str]] = set()
        entities: list[dict[str, str]] = []
        for ent in doc.ents:
            if ent.label_ not in TARGET_LABELS:
                continue
            normalized = self._normalize_value(ent.text)
            key = (ent.label_, normalized.lower())
            if key in seen:
                continue
            seen.add(key)
            entities.append({"text": ent.text.strip(), "label": ent.label_, "normalized": normalized})
        return entities

    def _extract_regex_entities(self, text: str) -> list[dict[str, str]]:
        entities: list[dict[str, str]] = []
        for match in self.NAME_RE.finditer(text):
            value = self._normalize_value(match.group(1))
            entities.append({"text": match.group(1).strip(), "label": "PERSON", "normalized": value})
        for match in self.NAME_ALT_RE.finditer(text):
            value = self._normalize_value(match.group(1))
            entities.append({"text": match.group(1).strip(), "label": "PERSON", "normalized": value})
        for match in self.ORG_RE.finditer(text):
            value = self._normalize_value(match.group(1))
            entities.append({"text": match.group(1).strip(), "label": "ORG", "normalized": value})
        for match in self.CLASS_RE.finditer(text):
            value = match.group(1)
            entities.append({"text": value, "label": "CARDINAL", "normalized": value})
        for match in self.LIVE_RE.finditer(text):
            value = self._normalize_value(match.group(1))
            entities.append({"text": match.group(1).strip(), "label": "GPE", "normalized": value})
        return self._dedupe_entities(entities)

    def _structured_facts(self, text: str, entities: list[dict[str, str]]) -> dict[str, Any]:
        facts: dict[str, Any] = {}
        name_match = self.NAME_RE.search(text) or self.NAME_ALT_RE.search(text)
        if name_match:
            facts["name"] = self._normalize_value(name_match.group(1))
        class_match = self.CLASS_RE.search(text)
        if class_match:
            facts["grade/class"] = class_match.group(1)
        favorite_match = self.FAVORITE_RE.search(text)
        if favorite_match:
            key = "favorite_" + re.sub(r"\W+", "_", favorite_match.group(1).strip().lower()).strip("_")
            facts[key] = self._normalize_value(favorite_match.group(2))
        org_match = self.ORG_RE.search(text)
        if org_match:
            facts["organization"] = self._normalize_value(org_match.group(1))
            
        # Additional identity-specific fields
        live_match = self.LIVE_RE.search(text)
        if live_match:
            facts["city/place"] = self._normalize_value(live_match.group(1))
        role_match = self.ROLE_RE.search(text)
        if role_match:
            facts["role"] = self._normalize_value(role_match.group(1))
        study_match = self.STUDY_RE.search(text)
        if study_match:
            facts["school"] = self._normalize_value(study_match.group(1))
        work_match = self.WORK_RE.search(text)
        if work_match:
            facts["organization"] = self._normalize_value(work_match.group(1))

        # Backfill structured facts using extracted named entities if not already set
        people = [entity["normalized"] for entity in entities if entity["label"] == "PERSON"]
        orgs = [entity["normalized"] for entity in entities if entity["label"] == "ORG"]
        dates = [entity["normalized"] for entity in entities if entity["label"] == "DATE"]
        places = [entity["normalized"] for entity in entities if entity["label"] == "GPE"]
        products = [entity["normalized"] for entity in entities if entity["label"] == "PRODUCT"]
        
        if "name" not in facts and people:
            facts["name"] = people[0]
        if orgs and "organization" not in facts:
            facts["organization"] = orgs[0]
        if dates and "date" not in facts:
            facts["date"] = dates[0] if len(dates) == 1 else dates
        if places and "city/place" not in facts:
            facts["city/place"] = places[0]
        if products and "product" not in facts:
            facts["product"] = products[0] if len(products) == 1 else products
        return facts

    @staticmethod
    def _normalize_value(value: str) -> str:
        cleaned = " ".join(value.strip(" .,\n\t").split())
        return cleaned[:1].upper() + cleaned[1:] if cleaned else cleaned

    @staticmethod
    def _dedupe_entities(entities: list[dict[str, str]]) -> list[dict[str, str]]:
        seen: set[tuple[str, str]] = set()
        result: list[dict[str, str]] = []
        for entity in entities:
            key = (entity["label"], entity["normalized"].lower())
            if key not in seen:
                seen.add(key)
                result.append(entity)
        return result
