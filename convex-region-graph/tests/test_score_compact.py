"""Region-only scoring with a fake model, and the score image."""
import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import score_compact as sc


class RegionOnlyScoringTests(unittest.TestCase):
    def run_hole(self, root):
        root = Path(root)
        (root / 'research').symlink_to(sc.ROOT / 'research')
        from prepare_scoring_data import map_path, prepare_file
        labels = root / 'outputs' / 'hole' / 'query_labeled_data_llm_01.json'
        prepare_file(map_path('hole'), map_name='hole', output=labels)
        contexts, targets = [], []

        def fake_ask(context, ids, args):
            contexts.append(context)
            targets.extend(ids)
            return {i: 50 for i in ids}, 100, 10

        args = argparse.Namespace(batch=4, num_ctx=16384, model='fake', output=root / 'runs')
        patches = [mock.patch.object(sc, 'ROOT', root), mock.patch.object(sc, 'ask', fake_ask)]
        if importlib.util.find_spec('matplotlib'):
            import plot_scores
            patches += [mock.patch.object(plot_scores, 'HERE', root),
                        mock.patch.object(plot_scores, 'OUTPUTS', root / 'outputs')]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            sc.score_map('hole', args)
        return root, json.loads(labels.read_text()), contexts, targets

    def test_only_regions_are_scored_and_portal_labels_stay_in_the_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            root, data, contexts, targets = self.run_hole(folder)
            self.assertEqual(targets, [r['id'] for r in data['regions']])
            for edge in data['connections']:
                self.assertIn(sc.edge_id(edge) + ' | ' + sc.label_text(edge), contexts[0])
            output = json.loads((root / 'outputs' / 'hole' / 'llm_scores.json').read_text())
            self.assertNotIn('connections', output)
            self.assertEqual(len(output['regions']), len(data['regions']))

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'matplotlib is not installed')
    def test_image_is_written_next_to_the_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            root, *_ = self.run_hole(folder)
            image = root / 'outputs' / 'hole' / 'llm_scores.png'
            self.assertEqual(image.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')


if __name__ == '__main__':
    unittest.main()
