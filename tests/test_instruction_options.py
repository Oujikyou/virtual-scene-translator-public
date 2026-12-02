import unittest

from instruction_options import parse_instruction_options


class InstructionOptionsTests(unittest.TestCase):
    def test_height_formats_and_default(self):
        for prompt, height in [("保留大剪影", 170), ("人物视作200cm", 200), ("人物身高2米", 200),
                               ("人物按1米7", 170), ("人物按2米估算", 200), ("人物身高1米70", 170), ("1米7", 170),
                               ("character height 1.8m", 180), ("1.9m tall character", 190),
                               ("画中角色视作1米7的人类", 170), ("人物身高2米；人物身高1.6米", 160)]:
            with self.subTest(prompt=prompt):
                self.assertAlmostEqual(parse_instruction_options(prompt)["reference_height_cm"], height)

    def test_scene_distances_do_not_change_height_or_position(self):
        options = parse_instruction_options("人物站在悬崖上，前方10米有岩石，桥长20米。")
        self.assertEqual(options, {"reference_height_cm": 170, "placement_mode": "camera", "origin_cm": [0, 0, 0]})

    def test_explicit_placement_and_units(self):
        for prompt, mode, origin in [("在世界原点生成", "world", [0, 0, 0]),
                                     ("spawn at world origin", "world", [0, 0, 0]),
                                     ("生成坐标 (100,200,0) cm", "world", [100, 200, 0]),
                                     ("spawn at (1,-2.5,0) m", "world", [100, -250, 0]),
                                     ("生成位置 X=100 Y=-200 Z=0 cm", "world", [100, -200, 0]),
                                     ("生成坐标（100，200，0）厘米", "world", [100, 200, 0]),
                                     ("在世界原点生成；在当前相机位置生成", "camera", [0, 0, 0])]:
            with self.subTest(prompt=prompt):
                options = parse_instruction_options(prompt)
                self.assertEqual(options["placement_mode"], mode)
                self.assertEqual(options["origin_cm"], origin)

    def test_invalid_explicit_values_fail(self):
        for prompt in ("人物身高0米", "人物身高-1米", "人物身高101米", "生成坐标 (1,2)", "生成位置 X=1 Y=2", "生成位置：随便某处", "生成坐标 (1,2,3) km"):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                parse_instruction_options(prompt)

    def test_negated_values_do_not_become_generation_options(self):
        for prompt in ("不要在世界原点生成", "不要在世界原点生成，默认当前相机", "do not spawn at world origin", "不要把人物视作2米", "人物不是2米", "不是2米的人类", "不要生成坐标 (100,200,0) cm"):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse_instruction_options(prompt), {"reference_height_cm": 170, "placement_mode": "camera", "origin_cm": [0, 0, 0]})


if __name__ == "__main__":
    unittest.main()
