import unittest
import json
from io import BytesIO
from unittest.mock import Mock, patch
from PIL import Image

from vision_contracts import remove_empty_regions, merge_boundaries
from vision_semantics import validate_choices, choose_boundaries


class VisionContractTests(unittest.TestCase):
    def test_multi_image_context_is_preserved_in_coarse_low_vram_mode(self):
        group = {'id':'near','label':'near wall','kind':'wall','depth':'foreground',
                 'bbox':[0,0,400,900], 'candidates':[{'id':1,'points':[[300,100],[320,800]],'solid_side':'left'}]}
        encoded = BytesIO()
        Image.new('RGB',(20,20)).save(encoded,'JPEG')
        call = Mock(return_value={'message':{'content':json.dumps({'choices':[{'id':'near','candidate_id':1}]})}})
        with patch('vision_semantics.inference_options', return_value={'num_ctx':4096,'num_gpu':12}):
            result = choose_boundaries(encoded.getvalue(), {'regions':[group], 'annotated_images':[encoded.getvalue()]},
                '保留山墙','local:model','coarse','auto',call)
        self.assertEqual(call.call_args.args[1]['options']['num_ctx'],8192)
        self.assertEqual(result['near']['solid_side'],'left')

    def test_empty_space_is_never_converted_to_terrain(self):
        logs = []
        regions = [{'id': 'wall', 'label': 'left near wall', 'kind': 'wall'},
                   {'id': 'gap', 'label': 'empty space', 'kind': 'ground'}]
        self.assertEqual(remove_empty_regions(regions, logs.append), regions[:1])
        self.assertEqual(len(logs), 1)

    def test_box_corners_are_not_accepted_as_a_main_boundary(self):
        regions = [{'id': 'wall', 'kind': 'wall'}]
        with self.assertRaisesRegex(ValueError, 'rectangles'):
            merge_boundaries(regions, {'boundaries': [{'id': 'wall', 'solid_side': 'left',
                'boundary': [[0, 0], [540, 0], [540, 550], [0, 550]]}]})

    def test_selection_cannot_pick_another_regions_candidate_or_invent_coordinates(self):
        groups = [{'id': 'near', 'candidates': [{'id': 1, 'points': [[100, 100], [200, 800]],
                   'solid_side': 'left'}]},
                  {'id': 'far', 'candidates': [{'id': 2, 'points': [[400, 200], [350, 600]],
                   'solid_side': 'left'}]}]
        valid = {'choices': [{'id': 'near', 'candidate_id': 1}, {'id': 'far', 'candidate_id': 2}]}
        result = validate_choices(groups, valid)
        self.assertEqual(result['near']['boundary'], groups[0]['candidates'][0]['points'])
        with self.assertRaises(ValueError):
            validate_choices(groups, {'choices': [{'id': 'near', 'candidate_id': 2}]})
        with self.assertRaises(ValueError):
            validate_choices(groups, {'choices': valid['choices'] + [valid['choices'][0]]})
        with self.assertRaises(ValueError):
            validate_choices(groups, {'choices': valid['choices'][:1]})
        with self.assertRaises(RuntimeError):
            validate_choices(groups, {'choices': [{'id': 'near', 'candidate_id': None}]})


if __name__ == '__main__':
    unittest.main()
