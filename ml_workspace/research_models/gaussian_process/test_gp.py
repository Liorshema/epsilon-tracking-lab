"""Run with python -m unittest discover -s .../gaussian_process -p test_gp.py."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from adaptive_tracking_gp import GaussianProcess, register_implementations, IMPLEMENTATION


class GPTests(unittest.TestCase):
    def setUp(self):
        self.X = np.linspace(-1, 1, 30)[:, None]
        self.y = np.sin(self.X)
        self.gp = GaussianProcess.fit(self.X, self.y, length_scale=.5, noise_std=.05)

    def test_shape_and_fit(self):
        self.assertEqual(self.gp.predict(self.X).shape, (30, 1))
        self.assertLess(np.sqrt(np.mean((self.gp.predict(self.X)-self.y)**2)), .03)

    def test_uncertainty(self):
        self.assertGreater(self.gp.predict_std([[10.]])[0], self.gp.predict_std([[0.]])[0])

    def test_invalid_input(self):
        with self.assertRaises(ValueError): self.gp.predict([[np.nan]])
        with self.assertRaises(ValueError): GaussianProcess.fit(self.X, self.y[:,0])

    def test_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.npz'
            self.gp.save(path)
            model = GaussianProcess.load(path)
            np.testing.assert_array_equal(model.predict(self.X), self.gp.predict(self.X))
            with self.assertRaises(FileExistsError): self.gp.save(path)

    def test_existing_registry(self):
        from robot_configuration.components import ComponentRegistry
        from robot_control.learning import ErrorContract, ModelSpec, BoundModel
        from robot_control.residual_models import register_model, load_model
        registry = ComponentRegistry()
        register_implementations(registry)
        contract = ErrorContract('distance_pointing', ('radial_error_m',), ('m',),
                                 'synthetic test only', 'odom', .25)
        spec = ModelSpec(contract, ('radial_error_m',), ('m',))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.npz'
            self.gp.save(path)
            ref = register_model(Path(tmp)/'models', identifier='gp-test', version='1',
                role='offline', implementation=IMPLEMENTATION, spec=spec,
                files={'model.npz':path},parameters={'file':'model.npz'},
                provenance={'kind':'integration_fixture'}, registry=registry)
            _, model = load_model(ref, registry=registry)
            np.testing.assert_array_equal(BoundModel(model,spec).predict(self.X), self.gp.predict(self.X))
            with self.assertRaises(FileExistsError):
                register_model(Path(tmp)/'models', identifier='gp-test', version='1',
                    role='offline', implementation=IMPLEMENTATION, spec=spec,
                    files={'model.npz':path}, parameters={'file':'model.npz'},
                    provenance={'kind':'integration_fixture'}, registry=registry)

if __name__ == '__main__': unittest.main()
