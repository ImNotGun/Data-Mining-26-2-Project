"""Small offline smoke test for the existing 30K snapshot, no raw data needed.
Run: python tests_test_recommender.py
"""
import unittest
from pathlib import Path
from src.recommender import (load_snapshot, recommend_known_user,
                             recommend_selected_games, recommend_tags)

ROOT = Path(__file__).resolve().parent


class TestSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_snapshot(ROOT / 'models/steam_demo')

    def test_snapshot_shape(self):
        m = self.model
        self.assertEqual(m['X'].shape[0], 24942)
        self.assertEqual(m['X'].shape[1], len(m['games']))

    def test_itemcf_known_user_excludes_seen(self):
        m = self.model
        items = recommend_known_user(m, 0, 10)
        self.assertEqual(len(items), 10)
        seen = set(m['seen'][0].indices)
        self.assertTrue(all(idx not in seen for idx, _ in items))
        self.assertEqual(len({i for i, _ in items}), 10)
        self.assertTrue(all(items[j][1] >= items[j+1][1] for j in range(9)))

    def test_hybrid_known_user(self):
        m = self.model
        items = recommend_known_user(m, 1, 5, 'CF + CBF 0.3')
        self.assertEqual(len(items), 5)
        self.assertFalse(set(i for i, _ in items) & set(m['seen'][1].indices))

    def test_pseudo_user_selection(self):
        m = self.model
        for strategy in ('Item-CF', 'CF + CBF 0.3', 'CBF'):
            items = recommend_selected_games(m, [10, 30, 40], 5, strategy)
            self.assertEqual(len(items), 5)
            self.assertFalse(set(i for i, _ in items) & {10, 30, 40})

    def test_tag(self):
        m = self.model
        tag = m['info']['content_tag_vocab'][0]
        self.assertEqual(len(recommend_tags(m, [tag], 3)), 3)
        self.assertEqual(recommend_tags(m, ['NONEXISTENT_TAG_9001'], 3), [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
