"""Invented corridors and occlusion topologies, independent of any photograph."""

from geometry_projection import make_camera


IMAGE_SIZE = (1600, 900)
REFERENCE_HEIGHT_CM = 200


def corridor_analysis():
    """Project a known rectangular floor, then add four simple side-wall bands."""
    person = [470, 400, 530, 800]
    camera = make_camera(IMAGE_SIZE, person, REFERENCE_HEIGHT_CM)
    floor_world = [[1200, -220, 0], [1200, 220, 0], [-60, 220, 0], [-60, -220, 0]]
    floor = [camera.screen(point) for point in floor_world]
    regions = [{"id": "corridor_ground", "label": "synthetic ground", "depth": "foreground", "kind": "ground",
                "points": floor, "boundary": floor[:2], "solid_side": "below"}]
    for side, start, end, solid_side in (("left", 0, 250, "left"), ("right", 750, 1000, "right")):
        inner = end if side == "left" else start
        regions.append({"id": side + "_near", "label": "synthetic side wall", "depth": "foreground", "kind": "wall",
                        "points": [[start, 100], [end, 100], [end, 650], [start, 650]],
                        "boundary": [[inner, 100], [inner, 650]], "solid_side": solid_side})
    for side, start, end, solid_side in (("left", 100, 400, "left"), ("right", 600, 900, "right")):
        inner = end if side == "left" else start
        regions.append({"id": side + "_far", "label": "synthetic distant wall", "depth": "background", "kind": "wall",
                        "points": [[start, 50], [end, 50], [end, 400], [start, 400]],
                        "boundary": [[inner, 50], [inner, 400]], "solid_side": solid_side})
    return {"version": 1, "regions": regions, "person_bbox": person}


def occluded_floor(shift=0, real_gap=False):
    """Cut one notch inside the person rectangle, optionally another outside it."""
    center, half_body, half_floor = 500 + shift, 50, 300
    left, right = center - half_floor, center + half_floor
    body_left, body_right = center - half_body, center + half_body
    top, bottom, notch_top = 600, 1000, 700
    points = [[left, top], [right, top], [right, bottom], [body_right, bottom],
              [body_right, notch_top], [body_left, notch_top], [body_left, bottom]]
    if real_gap:
        gap_left, gap_right = center - 200, center - 130
        points += [[gap_right, bottom], [gap_right, notch_top], [gap_left, notch_top], [gap_left, bottom]]
    points.append([left, bottom])
    return {"id": "synthetic_floor", "label": "synthetic floor", "kind": "ground", "depth": "foreground",
            "source": "pixel", "solid_side": "below", "points": points, "boundary": [[left, top], [right, top]]}


def occluded_person(shift=0):
    return [450 + shift, 450, 550 + shift, 1000]
