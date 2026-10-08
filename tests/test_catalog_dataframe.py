import copy
import unittest

from catalog import to_dataframe


class TestCatalogDataFrame(unittest.TestCase):
    def test_configuration_columns_and_metadata_without_mutation(self):
        records = [
            {"id": "first", "path": "first.pkl", "study": "sweep",
             "config": {"seed": 2, "composition": [2, 3],
                        "source": {"commit": "abc"}, "id": "config-id"}},
            {"id": "second", "path": "second.pkl", "study": "sweep",
             "config": {"seed": 3, "nvecs": 16}},
        ]
        original = copy.deepcopy(records)
        frame = to_dataframe(iter(records))
        self.assertEqual(frame["id"].tolist(), ["first", "second"])
        self.assertEqual(frame["seed"].tolist(), [2, 3])
        self.assertEqual(frame.loc[0, "composition"], [2, 3])
        self.assertEqual(frame.loc[0, "source"], {"commit": "abc"})
        self.assertEqual(frame.loc[1, "nvecs"], 16)
        self.assertNotIn("config", frame.columns)
        self.assertEqual(records, original)

    def test_empty_search(self):
        self.assertTrue(to_dataframe([]).empty)


if __name__ == "__main__":
    unittest.main()
