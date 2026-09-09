import unittest
import pickle

import pytest

from quickstats.components.modelling.predefined_models import GaussianModel
from quickstats.utils.common_utils import execute_multi_tasks

pytest.importorskip("ROOT", reason="ROOT is not available in this environment")

def _dummy_worker(model):
    """
    Module-level worker function to test multiprocessing.
    Must be defined at the top level so it can be pickled.
    """
    # 1. Test that the unpickled logger works without crashing
    model.stdout.info(f"Worker processing model: {model.name}")

    # 2. Test that ROOT C++ objects can be generated locally in the worker
    root_objs = model.to_root(return_components=True)

    # 3. Return a pure Python dictionary to avoid cross-process ROOT pointer errors
    return {
        'name': model.name,
        'pdf_class': root_objs['pdf'].ClassName(),
        'mean_val': model.parameters['mean'].value
    }


class TestAnalyticModelMultiprocessing(unittest.TestCase):

    def setUp(self):
        """Initialize a model with a modified state for testing."""
        self.model = GaussianModel(name="test_gauss")

        # Modify a parameter to ensure the state is preserved across processes
        self.model.parameters['mean'].value = 125.0

    def test_direct_pickling(self):
        """Test that the model survives a standard pickle dump and load."""
        # Serialize and Deserialize
        pickled_model = pickle.dumps(self.model)
        unpickled_model = pickle.loads(pickled_model)

        # Verify state preservation
        self.assertEqual(unpickled_model.name, "test_gauss")
        self.assertEqual(unpickled_model.parameters['mean'].value, 125.0)

        # Verify ROOT capability is intact after unpickling
        pdf = unpickled_model.to_root()
        self.assertIsNotNone(pdf)
        self.assertEqual(pdf.ClassName(), "RooGaussian")

    def test_execute_multi_tasks_compatibility(self):
        """Test the model inside an actual multiprocessing pool."""
        # Create a list of inputs for the workers
        models_to_test = [self.model, self.model, self.model]

        # Execute the tasks using your custom utility
        results = execute_multi_tasks(
            _dummy_worker,
            models_to_test,
            parallel=3,
            executor='process'
        )

        # Verify we got results from all 3 workers
        self.assertEqual(len(results), 3)

        # Verify the contents of the worker results
        for res in results:
            self.assertEqual(res['name'], "test_gauss")
            self.assertEqual(res['pdf_class'], "RooGaussian")
            self.assertEqual(res['mean_val'], 125.0)

if __name__ == '__main__':
    unittest.main()
