"""2D portal narrowness and class-1 connection label tests."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from build_graph import build_graph
from prepare_scoring_data import load_config, prepare, sigmoid
from score_maps import explanation_review_flags, score_prepared


ROOT = Path(__file__).resolve().parents[1]


def adjacent_regions():
    graph = build_graph({'regions': [
        {'id': 'A', 'polygon': [[0, 0], [1, 0], [1, 2], [0, 2]]},
        {'id': 'B', 'polygon': [[1, 0], [2, 0], [2, 2], [1, 2]]},
    ]}, required_clearance=0.15)
    graph['planning'] = {'start_regions': ['A'], 'goal_regions': ['B'], 'robot_radius': 0.1}
    return graph


class PortalLabelTests(unittest.TestCase):
    def test_narrow_computed_from_safe_portal_half_length_without_extra_1d_labels(self):
        graph = adjacent_regions()
        before = deepcopy(graph)
        result = prepare(graph, load_config())
        edge = result['connections'][0]
        self.assertNotIn('portal_1d', edge['memberships'])
        self.assertNotIn('short_safe_portal', edge['memberships'])
        self.assertAlmostEqual(edge['structural_features']['safe_portal_length'], 1.7)
        self.assertAlmostEqual(edge['structural_features']['intersection_inscribed_ball_radius'], 0.85)
        self.assertAlmostEqual(edge['structural_features']['normalized_width'], 8.5)
        expected_narrow = sigmoid(8.5, 2.0, 0.3, decreasing=True)
        self.assertAlmostEqual(edge['memberships']['narrow']['value'], expected_narrow)
        self.assertFalse(edge['memberships']['narrow']['active'])
        self.assertEqual(graph, before)

    def test_short_safe_portal_segment_triggers_narrow_label(self):
        graph = adjacent_regions()
        for e in graph['directed_edges']:
            e['safe_portal'] = [[1, 0.9], [1, 1.1]]
            e['safe_portal_width'] = 0.2
        edge = prepare(graph, load_config())['connections'][0]
        # half-length = 0.1, robot_radius = 0.1 -> normalized width = 1.0 < 2.0
        self.assertAlmostEqual(edge['structural_features']['normalized_width'], 1.0)
        self.assertTrue(edge['memberships']['narrow']['active'])
        self.assertIn('narrow', edge['labels'])

    def test_explicit_intersection_inradius_overrides_half_length_when_present(self):
        graph = adjacent_regions()
        for e in graph['directed_edges']:
            e['intersection_inscribed_ball_radius'] = 0.2
        edge = prepare(graph, load_config())['connections'][0]
        self.assertAlmostEqual(edge['structural_features']['normalized_width'], 2.0)
        self.assertAlmostEqual(edge['memberships']['narrow']['value'], 0.5)

    def test_point_robot_leaves_narrow_unavailable(self):
        graph = adjacent_regions()
        graph['planning']['robot_radius'] = 0
        edge = prepare(graph, load_config())['connections'][0]
        self.assertIsNone(edge['memberships']['narrow']['value'])
        self.assertEqual(edge['memberships']['narrow']['status'], 'unavailable')

    def test_all_prepared_maps_compute_class1_labels_without_unavailable_entries(self):
        for name in ('flappy', 'hole', 'narrow', 'room'):
            with self.subTest(map=name):
                path = ROOT / 'research/data' / name / 'graph.json'
                original = path.read_bytes()
                result = prepare(json.loads(original), load_config(), name)
                self.assertTrue(result['connections'])
                self.assertEqual(result['missing_features'], [])
                for e in result['connections']:
                    self.assertEqual(set(e['memberships']), {'narrow', 'critical', 'alternative_route'})
                    self.assertIsNotNone(e['memberships']['narrow']['value'])
                self.assertEqual(original, path.read_bytes())


class PortalScoringTests(unittest.TestCase):
    def test_llm_receives_precomputed_class1_labels_and_cannot_change_them(self):
        data = prepare(adjacent_regions(), load_config())
        frozen, calls = deepcopy(data), []
        def fake(task, payload, **kwargs):
            calls.append((task, payload, kwargs['prompt']))
            return {'status': 'scored', 'score': 0.5, 'reason': 'A retained connection.'}
        with tempfile.TemporaryDirectory() as directory:
            score_prepared(data, output=Path(directory) / 'scores.json', request_fn=fake)
        task = next(item for item in calls if item[0] == 'query_connection_priority')
        self.assertEqual(set(task[1]['item']['memberships']), {'narrow', 'critical', 'alternative_route'})
        self.assertEqual(data, frozen)

    def test_unsupported_narrow_claim_is_flagged(self):
        edge = prepare(adjacent_regions(), load_config())['connections'][0]
        flags = explanation_review_flags({'reason': 'This connection is narrow.'}, edge, connection=True)
        self.assertTrue(any('narrow' in flag for flag in flags))


if __name__ == '__main__':
    unittest.main()
