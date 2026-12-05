"""Independent GP output/serialization contract; scalar artifacts stay compatible."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import adaptive_tracking_gp as gp


class IndependentGPTests(unittest.TestCase):
    def setUp(self):
        self.X = np.column_stack([np.linspace(-1, 1, 24), np.linspace(-1, 1, 24)**2])
        self.y = np.column_stack([np.sin(self.X[:, 0]), 2*self.X[:, 1], -.3*self.X[:, 0]])

    def test_outputs_equal_individually_trained_scalars(self):
        model = gp.IndependentGaussianProcess.fit(
            self.X, self.y, length_scale=[.5, 1., 2.], noise_std=[.03, .1, .3])
        self.assertEqual(model.predict(self.X).shape, (24, 3))
        self.assertEqual(model.predict_std(self.X).shape, (24, 3))
        for j in range(3):
            scalar = gp.GaussianProcess.fit(self.X, self.y[:, [j]],
                length_scale=[.5, 1., 2.][j], noise_std=[.03, .1, .3][j])
            np.testing.assert_array_equal(model.predict(self.X)[:, j], scalar.predict(self.X)[:, 0])
            np.testing.assert_array_equal(model.predict_std(self.X)[:, j], scalar.predict_std(self.X))
        changed = self.y.copy(); changed[:, 2] *= 10
        other = gp.IndependentGaussianProcess.fit(self.X, changed,
            length_scale=[.5, 1., 2.], noise_std=[.03, .1, .3])
        np.testing.assert_array_equal(model.predict(self.X)[:, :2], other.predict(self.X)[:, :2])

    def test_numeric_roundtrip_and_no_overwrite(self):
        model = gp.IndependentGaussianProcess.fit(self.X, self.y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.npz'; model.save(path)
            with np.load(path, allow_pickle=False) as archive:
                self.assertTrue(all(archive[k].dtype.kind in 'iuf' for k in archive.files))
            loaded = gp.IndependentGaussianProcess.load(path)
            np.testing.assert_array_equal(loaded.predict(self.X), model.predict(self.X))
            np.testing.assert_array_equal(loaded.predict_std(self.X), model.predict_std(self.X))
            with self.assertRaises(FileExistsError): model.save(path)
            malformed = Path(tmp)/'bad.npz'
            np.savez(malformed, schema_version=1, outputs=3)
            with self.assertRaises(ValueError): gp.IndependentGaussianProcess.load(malformed)

    def test_invalid_shapes_and_parameters_fail(self):
        for y in (self.y[:, 0], np.empty((24, 0)), self.y[:20], np.full((24, 3), np.nan)):
            with self.assertRaises(ValueError): gp.IndependentGaussianProcess.fit(self.X, y)
        for value in ([1., 2.], [1., -1., 1.], float('inf')):
            with self.assertRaises(ValueError):
                gp.IndependentGaussianProcess.fit(self.X, self.y, length_scale=value)
        model = gp.IndependentGaussianProcess.fit(self.X, self.y)
        with self.assertRaises(ValueError): model.predict([[1.]])

    def test_existing_registry_and_immutable_three_output_artifact(self):
        from robot_configuration.components import ComponentRegistry
        from robot_control.learning import ErrorContract, ModelSpec, BoundModel
        from robot_control.residual_models import register_model, load_model
        registry = ComponentRegistry(); gp.register_implementations(registry)
        contract = ErrorContract('distance_pointing',
            ('radial_error_m', 'pointing_tangent_1_rad', 'pointing_tangent_2_rad'),
            ('m', 'rad', 'rad'), 'synthetic fixture only', 'odom', .25,
            chart_id='synthetic forward-hemisphere fixture')
        spec = ModelSpec(contract, ('radial_error_m', 'radial_error_m__rate'), ('m', 'm/s'))
        model = gp.IndependentGaussianProcess.fit(self.X, self.y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.npz'; model.save(path)
            args = dict(identifier='three-output-test', version='1', role='offline',
                implementation=gp.INDEPENDENT_IMPLEMENTATION, spec=spec,
                files={'model.npz': path}, parameters={'file': 'model.npz'},
                provenance={'kind': 'integration_fixture'}, registry=registry)
            reference = register_model(Path(tmp)/'models', **args)
            _, loaded = load_model(reference, registry=registry)
            np.testing.assert_array_equal(BoundModel(loaded, spec).predict(self.X), model.predict(self.X))
            with self.assertRaises(FileExistsError): register_model(Path(tmp)/'models', **args)


if __name__ == '__main__': unittest.main()
