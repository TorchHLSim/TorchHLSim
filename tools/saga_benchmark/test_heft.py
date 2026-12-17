import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


if importlib.util.find_spec("saga"):
    import heft
else:
    heft = None


@unittest.skipIf(heft is None, "SAGA is not installed in this environment")
class HeftAdapterTests(unittest.TestCase):
    def test_related_machine_conversion_and_zero_costs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dag.ini"
            path.write_text(
                "task 1 10 20\ntask 2 30 40\ntask 3 0 0\n"
                "comm 1 2 0\ncomm 3 2 2\n", encoding="utf-8"
            )
            network, graph, n, edges, processors, replaced, super_nodes = heft.load_instance(path)
            self.assertEqual((n, edges, processors, replaced, super_nodes), (3, 2, 2, 2, 1))
            self.assertAlmostEqual(network.get_node("0").speed, 1.25)
            self.assertAlmostEqual(network.get_node("1").speed, 25 / 30)
            self.assertEqual(graph.get_task("1").cost, 15)
            self.assertEqual(graph.get_task("3").cost, 1e-6)

    def test_validation_rejects_duplicate_scheduled_task(self):
        task = SimpleNamespace(name="1")
        schedule = SimpleNamespace(mapping={"0": [task, task]})
        graph = SimpleNamespace(tasks=[task])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            heft.validate_schedule(schedule, graph, None)


if __name__ == "__main__":
    unittest.main()
