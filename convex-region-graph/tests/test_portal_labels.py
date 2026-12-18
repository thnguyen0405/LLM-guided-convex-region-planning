"""Edge condition of G_CR and the opening-width narrow label (report Section 3.8.2)."""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest

from build_graph import build_graph, build_pipeline, shared_portal
from prepare_scoring_data import REMOVED_LABELS, load_config, prepare
from score_maps import LABEL_NAMES, context_for, explanation_review_flags, score_prepared

ROOT = Path(__file__).resolve().parents[1]
MAPS = ('flappy', 'hole', 'narrow', 'room')


def two_regions(width=2., clearance=0.15, right=None):
    graph = build_graph({'regions': [
        {'id': 'A', 'polygon': [[0, 0], [1, 0], [1, width], [0, width]]},
        {'id': 'B', 'polygon': right or [[1, 0], [2, 0], [2, width], [1, width]]},
    ]}, required_clearance=clearance)
    graph['planning'] = {'start_regions': ['A'], 'goal_regions': ['B'], 'robot_radius': 0.1}
    return graph


class EdgeConditionTests(unittest.TestCase):
    def test_edge_exists_iff_opening_is_at_least_twice_the_clearance(self):
        for width, expected in ((0.31, 2), (0.3, 2), (0.299, 0)):
            with self.subTest(width=width):
                self.assertEqual(len(two_regions(width)['directed_edges']), expected)

    def test_equality_keeps_the_midpoint_as_safe_portal_and_can_be_prepared(self):
        graph = two_regions(0.3)
        for point in graph['directed_edges'][0]['safe_portal']:
            self.assertAlmostEqual(point[0], 1)
            self.assertAlmostEqual(point[1], 0.15)
        self.assertEqual(prepare(graph, load_config())['query']['status'], 'connected')

    def test_overlap_point_contact_and_disjoint_regions_have_no_edge(self):
        for right in ([[0.5, 0], [2, 0], [2, 2], [0.5, 2]],
                      [[1, 2], [2, 2], [2, 3], [1, 3]],
                      [[3, 0], [4, 0], [4, 2], [3, 2]]):
            self.assertEqual(two_regions(right=right)['directed_edges'], [])

    def test_collinear_vertices_do_not_shorten_the_opening(self):
        right = [[1, 0], [2, 0], [2, 2], [1, 2], [1, 1.2], [1, 0.7]]
        edge = two_regions(right=right)['directed_edges'][0]
        self.assertAlmostEqual(edge['portal_width'], 2)
        a = [(0, 0), (1, 0), (1, 0.5), (1, 2), (0, 2)]
        self.assertAlmostEqual(math.dist(*shared_portal(a, [tuple(p) for p in right], 1e-9)), 2)


class NarrowLabelTests(unittest.TestCase):
    def test_narrow_uses_full_opening_over_robot_diameter(self):
        for opening, expected in ((0.4, .5), (0.34, 1/(1+math.exp(-1))), (0.46, 1/(1+math.exp(1)))):
            edge = prepare(two_regions(opening), load_config())['connections'][0]
            self.assertAlmostEqual(edge['structural_features']['normalized_width'], opening/0.2)
            self.assertAlmostEqual(edge['memberships']['narrow']['value'], expected)

    def test_point_robot_or_missing_opening_is_unavailable_not_zero(self):
        graph = two_regions()
        graph['planning']['robot_radius'] = 0
        self.assertIsNone(prepare(graph, load_config())['connections'][0]['memberships']['narrow']['value'])
        graph = two_regions()
        for edge in graph['directed_edges']:
            del edge['portal_width']
        self.assertIsNone(prepare(graph, load_config())['connections'][0]['memberships']['narrow']['value'])


class VocabularyTests(unittest.TestCase):
    def test_vocabulary_matches_report_without_portal_1d(self):
        self.assertEqual(set(LABEL_NAMES), {'spacious', 'corridor', 'junction', 'dead_end', 'pocket',
                                            'narrow', 'critical', 'alternative_route'})
        data = prepare(two_regions(), load_config())
        used = set(data['regions'][0]['memberships']) | set(data['connections'][0]['memberships'])
        self.assertEqual(used, set(LABEL_NAMES))

    def test_outdated_configuration_is_rejected(self):
        for name in REMOVED_LABELS:
            config = load_config()
            config['label_rules'][name] = {}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'config.json'
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, 'Outdated'):
                    load_config(path)

    def test_all_maps_satisfy_edge_condition_and_have_no_missing_labels(self):
        for name in MAPS:
            with self.subTest(map=name):
                source = json.loads((ROOT / 'research/data' / name / 'map.json').read_text())
                graph, _, _ = build_pipeline(source)
                result = prepare(graph, load_config(), name)
                minimum = 2*(source['map']['robot_radius'] + source['map']['safety_margin'])
                self.assertAlmostEqual(graph['edge_condition']['minimum_portal_width'], minimum)
                self.assertTrue(all(e['portal_width'] >= minimum-1e-8 for e in result['connections']))
                self.assertEqual(result['missing_features'], [])

    def test_llm_receives_precomputed_labels_and_cannot_change_them(self):
        data = prepare(two_regions(), load_config())
        frozen, calls = deepcopy(data), []
        def fake(task, payload, **kwargs):
            calls.append((payload, kwargs['prompt']))
            return {'status': 'scored', 'score': 0.5, 'reason': 'A wide connection.'}
        with tempfile.TemporaryDirectory() as directory:
            score_prepared(data, output=Path(directory) / 'scores.json', request_fn=fake)
        for payload, prompt in calls:
            text = json.dumps(payload) + prompt
            self.assertFalse(any(name in text for name in ('portal_1d', 'short_safe_portal')))
        self.assertEqual(set(context_for(data)['label_evidence']), set(LABEL_NAMES))
        self.assertEqual(data, frozen)

    def test_unsupported_narrow_and_spacious_claims_are_flagged(self):
        data = prepare(two_regions(), load_config())
        edge = data['connections'][0]
        self.assertTrue(explanation_review_flags({'reason': 'This is a narrow portal.'}, edge, connection=True))
        region = deepcopy(data['regions'][0])
        region['memberships']['spacious']['active'] = False
        self.assertTrue(explanation_review_flags({'reason': 'A spacious region.'}, region))


if __name__ == '__main__':
    unittest.main()
