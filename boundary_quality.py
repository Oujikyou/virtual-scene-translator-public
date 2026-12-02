"""Deterministic checks of finite model choices; never calls a model or UE."""

import cv2
import numpy as np


def _ordered(points):
    return sorted(points, key=lambda p: p[1])


def _coverage(candidate, bbox):
    ys = [p[1] for p in candidate["points"]]
    return (max(ys) - min(ys)) / max(1, bbox[3] - bbox[1])


def _u_at(points, v):
    ordered = _ordered(points)
    values = []
    for a, b in zip(ordered[:-1], ordered[1:]):
        if a[1] <= v <= b[1] and b[1] > a[1]:
            values.append(a[0] + (b[0] - a[0]) * (v - a[1]) / (b[1] - a[1]))
    return float(np.mean(values)) if values else min(ordered, key=lambda p: abs(p[1] - v))[0]


def _foot_distance(candidate, person, bbox):
    foot = np.array([(person[0] + person[2]) / 2, person[3]], np.float32)
    points = np.asarray(candidate["points"], np.float32)
    distance = np.inf
    for a, b in zip(points[:-1], points[1:]):
        vector = b - a
        t = np.clip(float((foot - a) @ vector) / max(1, float(vector @ vector)), 0, 1)
        distance = min(distance, np.linalg.norm(foot - a - t * vector))
    return float(distance / max(1, np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])))


def _complete_chain(polygon, selected, bbox, person):
    """Extend a short chosen side along the closest extremal SAM side, not both sides."""
    if len(polygon) < 3:
        return None
    ymin, ymax = min(p[1] for p in polygon), max(p[1] for p in polygon)
    chains = [[], []]
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    for y in np.linspace(ymin + 1, ymax - 1, 40):
        xs = [a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) for a, b in edges
              if min(a[1], b[1]) <= y <= max(a[1], b[1]) and abs(b[1] - a[1]) > 1e-6]
        if xs:
            chains[0].append([min(xs), y])
            chains[1].append([max(xs), y])
    def difference(chain):
        return np.mean([abs(_u_at(chain, p[1]) - p[0]) for p in selected["points"]])
    chains = [c for c in chains if len(c) > 2]
    if not chains:
        return None
    chain = min(chains, key=difference)
    if difference(chain) > max(12, (bbox[2] - bbox[0]) * .25):
        return None
    # Below a body occlusion, continue the visible long edge across the notch.
    if person is not None:
        visible = [p for p in chain if not (person[0] - 8 <= p[0] <= person[2] + 8 and person[1] <= p[1] <= person[3])]
        if len(visible) >= 5 and len(visible) < len(chain):
            recent = visible[-min(10, len(visible)):]
            slope, intercept = np.polyfit([p[1] for p in recent], [p[0] for p in recent], 1)
            for p in chain:
                if person[0] - 8 <= p[0] <= person[2] + 8 and person[1] <= p[1] <= person[3]:
                    p[0] = float(np.clip(slope * p[1] + intercept, bbox[0], bbox[2]))
    epsilon = max(4, np.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1]) * .012)
    points = cv2.approxPolyDP(np.asarray(chain, np.float32), epsilon, False).reshape(-1, 2)
    while len(points) > 6:
        epsilon *= 1.2
        points = cv2.approxPolyDP(np.asarray(chain, np.float32), epsilon, False).reshape(-1, 2)
    return np.round(points, 2).tolist() if len(points) >= 2 else None


def correct_boundary_choices(regions, candidate_groups, choices, person_bbox=None, on_progress=None):
    """Return guidance plus public model/rule provenance for every region decision."""
    progress = on_progress or (lambda _message: None)
    groups = {g["id"]: g for g in candidate_groups}
    if isinstance(choices, dict) and "choices" in choices:
        proposed = {row["id"]: row["candidate_id"] for row in choices["choices"]}
    else:
        proposed = {}
        for identifier, choice in choices.items():
            match = next((c for c in groups[identifier]["candidates"]
                          if c["points"] == choice.get("boundary") and c["solid_side"] == choice.get("solid_side")), None)
            proposed[identifier] = match["id"] if match else None
    guidance, decisions = {}, []
    walls = [r for r in regions if r.get("kind") == "wall"]
    for region in regions:
        if region["id"] not in groups:
            continue
        identifier, group = region["id"], groups[region["id"]]
        bbox, candidates = group["bbox"], group["candidates"]
        selected = next((c for c in candidates if c["id"] == proposed.get(identifier)), None)
        if selected is None:
            raise RuntimeError(f"结构 {identifier} 没有有效候选选择，不能编造主边界。")
        chosen, reasons = selected, []
        kind = region.get("kind")
        if kind == "wall":
            side = selected["solid_side"]
            near = region.get("depth") == "foreground"
            neighbors = [r for r in walls if r["id"] != identifier and r.get("depth") != "foreground"
                         and (r["bbox"][0] + r["bbox"][2] < 1000) == (side == "left")]
            def wall_score(candidate):
                points = _ordered(candidate["points"])
                span = _coverage(candidate, bbox)
                top, bottom = points[0], points[-1]
                outward = (bottom[0] - top[0]) * (1 if side == "right" else -1)
                if near and outward < -(bbox[2] - bbox[0]) * .08:
                    return -10
                score = min(1, span)
                if near and neighbors:
                    y = bbox[1] + (bbox[3] - bbox[1]) * .20
                    inner = []
                    for neighbor in neighbors:
                        g = groups.get(neighbor["id"], {})
                        anchor = next((c for c in g.get("candidates", []) if c["id"] == proposed.get(neighbor["id"])), None)
                        if anchor:
                            inner.append(_u_at(anchor["points"], y))
                    if inner:
                        edge = float(np.mean(inner))
                        gap = (_u_at(candidate["points"], y) - edge) * (1 if side == "right" else -1)
                        if gap < (bbox[2] - bbox[0]) * .08:
                            return -5
                        score -= gap / max(1, bbox[2] - bbox[0])
                return float(score)
            if near and wall_score(selected) < .1:
                best = max(candidates, key=wall_score)
                if wall_score(best) > wall_score(selected) + .2:
                    chosen = best
                    reasons.append("近墙主边方向或与远墙的分界不一致，改用朝向空间开口的完整候选")
            if not near and _coverage(chosen, bbox) < .50:
                polygon = group.get("points", region.get("points", []))
                complete = _complete_chain(polygon, chosen, bbox, person_bbox)
                if complete is not None and _coverage({"points": complete}, bbox) > _coverage(chosen, bbox) + .15:
                    chosen = {**chosen, "points": complete}
                    reasons.append("所选远墙边覆盖不足，沿对应SAM空间侧主链延伸并连接人物遮挡")
        elif kind == "ground" and person_bbox is not None:
            rear = (selected["solid_side"] == "below" and np.mean([p[1] for p in selected["points"]])
                    < person_bbox[3] - (bbox[3] - bbox[1]) * .35)
            def ground_score(candidate):
                side_score = 0 if candidate["solid_side"] == "below" else .45
                distance = _foot_distance(candidate, person_bbox, bbox)
                coverage = min(1, _coverage(candidate, bbox))
                return side_score + coverage * .15 - distance * 2
            if rear or _foot_distance(selected, person_bbox, bbox) > .30:
                best = max(candidates, key=ground_score)
                if best["solid_side"] != "below" and ground_score(best) > ground_score(selected) + .2:
                    chosen = best
                    reasons.append("所选线是人物后方地面边，改用脚部附近的悬崖前沿并保留实体侧")
        source = "rule" if reasons else "model"
        reason = "；".join(reasons) if reasons else "模型候选通过覆盖与空间一致性检查"
        guidance[identifier] = {"boundary": chosen["points"], "solid_side": chosen["solid_side"]}
        decisions.append({"id": identifier, "candidate_id": chosen["id"],
                          "selection_source": source, "reason": reason})
        if reasons:
            progress(f"主边检查 {region.get('label', identifier)}：{reason}（模型建议{selected['id']} → 规则{chosen['id']}）。")
    return {"guidance": guidance, "decisions": decisions}
