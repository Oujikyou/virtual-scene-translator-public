import unittest

from boundary_quality import correct_boundary_choices


def option(identifier, points, side):
    return {"id": identifier, "points": points, "solid_side": side, "source": "image_edge"}


class BoundaryQualityTests(unittest.TestCase):
    def test_near_wall_rejects_reverse_slope_and_uses_opening_facing_candidate(self):
        regions = [
            {"id": "near", "kind": "wall", "depth": "foreground", "bbox": [500, 0, 1000, 1000]},
            {"id": "far", "kind": "wall", "depth": "background", "bbox": [500, 0, 650, 900]},
        ]
        groups = [
            {"id": "near", "bbox": regions[0]["bbox"], "candidates": [
                option(1, [[680, 30], [850, 950]], "right"),
                option(2, [[980, 100], [740, 950]], "right"),
                option(3, [[550, 50], [610, 900]], "right")]},
            {"id": "far", "bbox": regions[1]["bbox"], "candidates": [option(1, [[550, 50], [610, 900]], "right")]},
        ]
        logs = []
        result = correct_boundary_choices(regions, groups, {"choices": [
            {"id": "near", "candidate_id": 2}, {"id": "far", "candidate_id": 1}]}, on_progress=logs.append)
        self.assertEqual(result["guidance"]["near"]["boundary"], groups[0]["candidates"][0]["points"])
        self.assertEqual(result["decisions"][0]["selection_source"], "rule")
        self.assertTrue(logs)

    def test_far_wall_partial_edge_extends_along_same_polygon_side(self):
        region = {"id": "far", "kind": "wall", "depth": "background", "bbox": [300, 0, 550, 900]}
        group = {"id": "far", "bbox": region["bbox"],
                 "points": [[320, 50], [530, 50], [500, 850], [330, 850]],
                 "candidates": [option(1, [[522, 250], [518, 360]], "left")]}
        result = correct_boundary_choices([region], [group], {"choices": [{"id": "far", "candidate_id": 1}]})
        line = result["guidance"]["far"]["boundary"]
        self.assertLess(min(p[1] for p in line), 100)
        self.assertGreater(max(p[1] for p in line), 800)
        self.assertGreater(min(p[0] for p in line), 480)
        self.assertLessEqual(len(line), 6)

    def test_ground_rear_edge_is_replaced_by_foot_relative_brink(self):
        region = {"id": "floor", "kind": "ground", "depth": "foreground", "bbox": [0, 300, 800, 1000]}
        group = {"id": "floor", "bbox": region["bbox"], "candidates": [
            option(1, [[100, 400], [650, 650]], "below"),
            option(2, [[500, 950], [700, 740]], "left")]}
        result = correct_boundary_choices([region], [group], {"choices": [{"id": "floor", "candidate_id": 1}]},
                                          person_bbox=[450, 500, 550, 960])
        self.assertEqual(result["decisions"][0]["candidate_id"], 2)
        self.assertEqual(result["guidance"]["floor"]["solid_side"], "left")
        self.assertIn("脚部", result["decisions"][0]["reason"])

    def test_valid_model_choice_is_preserved_and_unlisted_objects_are_untouched(self):
        near = {"id": "near", "kind": "wall", "depth": "foreground", "bbox": [0, 0, 500, 800]}
        object_region = {"id": "column", "kind": "column", "depth": "midground", "bbox": [700, 300, 750, 700]}
        candidate = option(1, [[400, 50], [390, 750]], "left")
        group = {"id": "near", "bbox": near["bbox"], "candidates": [candidate]}
        result = correct_boundary_choices([near, object_region], [group],
                                          {"near": {"boundary": candidate["points"], "solid_side": "left"}})
        self.assertEqual(set(result["guidance"]), {"near"})
        self.assertEqual(result["decisions"][0]["selection_source"], "model")
        self.assertEqual(result["guidance"]["near"]["boundary"], candidate["points"])


if __name__ == "__main__":
    unittest.main()
