"""Synthetic occlusion and crop boundaries must connect to visible ground."""

import copy
import math
import unittest

from geometry_ground import build_ground
from geometry_projection import contains_world, make_camera
from tests.synthetic_spatial import IMAGE_SIZE, REFERENCE_HEIGHT_CM, occluded_floor, occluded_person


def connected_to_feet(floors):
    yaw = math.radians(floors[0]["rotation_deg"][1])
    def touching(a, b):
        dx, dy = b["center_cm"][0] - a["center_cm"][0], b["center_cm"][1] - a["center_cm"][1]
        local = [math.cos(yaw) * dx + math.sin(yaw) * dy,
                 -math.sin(yaw) * dx + math.cos(yaw) * dy]
        return all(abs(local[i]) <= (a["size_cm"][i] + b["size_cm"][i]) / 2 + 1e-6 for i in (0, 1))
    reached = {i for i, item in enumerate(floors) if contains_world(item, [0, 0, 0])}
    while reached:
        added = {i for i, item in enumerate(floors) if any(touching(item, floors[j]) for j in reached)}
        if added <= reached:
            break
        reached |= added
    return len(reached) == len(floors)


class GroundCompletionTests(unittest.TestCase):
    def test_body_occlusion_and_crop_connect_feet_to_broad_visible_floor(self):
        for shift in (-60, 0, 60):
            with self.subTest(shift=shift):
                region = occluded_floor(shift)
                original = copy.deepcopy(region)
                camera = make_camera(IMAGE_SIZE, occluded_person(shift), REFERENCE_HEIGHT_CM)
                floors = build_ground(region, camera, REFERENCE_HEIGHT_CM, 0)
                self.assertTrue(any(contains_world(item, [0, 0, 0]) for item in floors))
                self.assertTrue(connected_to_feet(floors))
                self.assertLessEqual(len(floors), 3)
                # A tiny foot pedestal satisfies support alone; these checks
                # require the same connected surface to reach visible terrain.
                self.assertGreater(max(math.hypot(*item["size_cm"][:2]) for item in floors), REFERENCE_HEIGHT_CM * 2)
                self.assertGreater(sum(item["size_cm"][0] * item["size_cm"][1] for item in floors), REFERENCE_HEIGHT_CM ** 2 * 2)
                visible = camera.ground([300 + shift, 750], REFERENCE_HEIGHT_CM * 18)
                self.assertTrue(any(contains_world(item, visible) for item in floors))
                for point in ([900 + shift, 750], [900 + shift, 900]):
                    self.assertFalse(any(contains_world(item, camera.ground(point, REFERENCE_HEIGHT_CM * 18)) for item in floors))
                self.assertEqual(region, original)

    def test_completion_preserves_real_gap_outside_the_person(self):
        region = occluded_floor(real_gap=True)
        camera = make_camera(IMAGE_SIZE, occluded_person(), REFERENCE_HEIGHT_CM)
        floors = build_ground(region, camera, REFERENCE_HEIGHT_CM, 0)
        self.assertTrue(any(contains_world(item, [0, 0, 0]) for item in floors))
        self.assertTrue(connected_to_feet(floors))
        real_gap = camera.ground([335, 850], REFERENCE_HEIGHT_CM * 18)
        self.assertFalse(any(contains_world(item, real_gap) for item in floors))


if __name__ == "__main__":
    unittest.main()
