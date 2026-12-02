"""Normalize model-local identifiers without changing scene measurements."""

import re


PREDICATES = ("above", "below", "in_front_of", "behind", "connects", "supports")
MAX_ENTITIES = 10
MAX_RELATIONS = 12


def normalize_split_ids(data, on_progress=None):
    """Keep distinct objects and discard relations with ambiguous old endpoints.

    This is an ingestion step, not a replacement for strict contract validation.
    Invalid entities/relations remain available for the validator to reject.
    """
    if not isinstance(data, dict) or not isinstance(data.get("entities"), list) or not isinstance(data.get("relations"), list):
        return data
    if len(data["entities"]) > MAX_ENTITIES or len(data["relations"]) > MAX_RELATIONS:
        return data
    groups = {}
    for row in data["entities"]:
        identifier = row.get("id") if isinstance(row, dict) else None
        if not isinstance(identifier, str) or len(identifier) > 40 or not re.fullmatch(r"[A-Za-z0-9_-]+", identifier) or identifier == "person":
            return data
        groups.setdefault(identifier, []).append(row)
    split_ids = {identifier for identifier, rows in groups.items()
                 if len(rows) > 1 and any(any(row.get(field) != rows[0].get(field)
                                             for field in ("bbox", "category", "depth")) for row in rows[1:])}
    if not split_ids:
        return data
    reserved, counts, entities = set(groups), {}, []
    for row in data["entities"]:
        identifier = row["id"]
        if identifier in split_ids:
            number = counts.get(identifier, 0) + 1
            candidate = identifier[:35] + "_" + str(number)
            while candidate in reserved:
                number += 1
                candidate = identifier[:35] + "_" + str(number)
            counts[identifier] = number
            reserved.add(candidate)
            if on_progress:
                on_progress(f"[DEBUG_FIX] inventory_ids: id={identifier} -> {candidate}, "
                            f"category={row.get('category')}, depth={row.get('depth')}, bbox={row.get('bbox')}")
            row = {**row, "id": candidate}
        entities.append(row)
    relation_ids = set(groups)
    if isinstance(data.get("person"), dict) and data["person"].get("pose") in ("standing", "seated", "other"):
        relation_ids.add("person")
    relations = [row for row in data["relations"]
                 if not (isinstance(row, dict) and set(row) == {"subject", "predicate", "object"}
                         and isinstance(row["subject"], str) and isinstance(row["object"], str)
                         and row["subject"] in relation_ids and row["object"] in relation_ids and row["predicate"] in PREDICATES
                         and (row["subject"] in split_ids or row["object"] in split_ids))]
    if on_progress:
        on_progress(f"语义校验：为 {len(split_ids)} 组重名对象分配唯一 id，保留各自轮廓，"
                    f"舍弃 {len(data['relations']) - len(relations)} 条端点不明确的关系。")
    return {**data, "entities": entities, "relations": relations}
