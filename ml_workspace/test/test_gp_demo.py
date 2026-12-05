"""Release demonstration: causal owner reuse, independent splits and isolated outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


def demo():
    from ml_workspace.scripts import gp_demo
    return gp_demo


def test_exactly_one_clean_notebook():
    import nbformat
    paths = list((ROOT / 'ml_workspace/notebooks').glob('*.ipynb'))
    assert [p.name for p in paths] == ['gaussian_process_demo.ipynb']
    book = nbformat.read(paths[0], as_version=4)
    assert all(not c.get('outputs') and c.get('execution_count') is None
               for c in book.cells if c.cell_type == 'code')
    assert 'synthetic' in '\n'.join(c.source for c in book.cells).lower()


def test_synthetic_sequences_are_repeatable_independent_and_honestly_labeled():
    a, b = demo().synthetic_observations(11), demo().synthetic_observations(12)
    pd.testing.assert_frame_equal(a, demo().synthetic_observations(11))
    assert a.attrs['kind'] == 'synthetic_observed_errors'
    assert not a.equals(b)
    assert list(a.columns) == ['time', *demo().COMPONENTS]
    assert a.notna().all().all()


def test_preparation_reuses_owner_features_and_forward_matching_without_leakage():
    from robot_control.learning import CausalErrorFeatures, ModelSpec, ErrorObservation, feature_dictionary
    d = demo(); observed = d.synthetic_observations(11, samples=30)
    contract = d.synthetic_contract(.25)
    names = list(contract.components) + [n+'__rate' for n in contract.components]
    frame = d.prepare_observations(observed, trajectory_id='synthetic-train', contract=contract, features=names)
    dictionary = feature_dictionary(contract, history_steps=1)
    spec = ModelSpec(contract, tuple(names), tuple(dictionary[n]['unit'] for n in names))
    projector = CausalErrorFeatures(spec); projector.start_run('synthetic-train')
    for i, row in observed.iterrows():
        observation = ErrorObservation('synthetic-train', contract, row.time, 1000+row.time,
                                       row[list(contract.components)].to_numpy())
        if i == 0:
            with pytest.raises(ValueError, match='history'): projector.capture(observation)
        else:
            np.testing.assert_array_equal(projector.capture(observation).X[0], frame.loc[i, names])
    complete = frame.loc[frame.sample_complete]
    assert (complete.label_time >= complete.source_time+.25-1e-12).all()
    assert (complete.label_time <= complete.source_time+.26+1e-12).all()
    changed = observed.copy(); changed.loc[20:, list(contract.components)] += 10
    other = d.prepare_observations(changed, trajectory_id='synthetic-train', contract=contract, features=names)
    pd.testing.assert_frame_equal(frame.loc[:19, names], other.loc[:19, names])
    assert not frame.label_radial_error_m.equals(other.label_radial_error_m)
    assert not frame.iloc[0].features_complete
    assert not frame.iloc[-1].label_available


def test_invalid_order_missing_values_and_duplicate_features_rejected():
    d = demo(); frame = d.synthetic_observations(11, samples=20); c = d.synthetic_contract()
    for invalid in [frame.iloc[::-1], frame.assign(time=0.), frame.assign(radial_error_m=np.nan)]:
        with pytest.raises(ValueError):
            d.prepare_observations(invalid, trajectory_id='bad', contract=c, features=list(c.components))
    with pytest.raises(ValueError):
        d.prepare_observations(frame, trajectory_id='bad', contract=c, features=['radial_error_m']*2)


def test_ordinary_workspace_package_does_not_install_test_providers():
    import tomllib
    project = tomllib.loads((ROOT/'ml_workspace/pyproject.toml').read_text())
    assert project['project']['name'] == 'adaptive-tracking-ml'
    assert not project['project'].get('entry-points')
    assert not any('test' in p or 'adaptations' in p for p in project['tool']['setuptools']['packages'])



def test_git_ignores_local_research_outputs_but_keeps_data_scaffolding():
    import subprocess
    ignored = ['.venv-ml/pyvenv.cfg', '.venv-ml/lib/python3.12/site-packages/example.py',
        'ml_workspace/notebooks/.ipynb_checkpoints/demo-checkpoint.ipynb',
        'ml_workspace/notebooks/outputs/model.npz',
        'ml_workspace/data/raw/example/manifest.json', 'ml_workspace/data/processed/example/data.csv',
        'ml_workspace/scripts/__pycache__/gp_demo.cpython-312.pyc']
    result = subprocess.run(['git', 'check-ignore', '--stdin'], cwd=ROOT,
        input='\n'.join(ignored)+'\n', text=True, capture_output=True, check=False)
    assert set(result.stdout.splitlines()) == set(ignored)
    kept = ['ml_workspace/data/raw/.gitkeep', 'ml_workspace/data/processed/.gitkeep',
            'ml_workspace/notebooks/gaussian_process_demo.ipynb']
    result = subprocess.run(['git', 'check-ignore', '--no-index', '--stdin'], cwd=ROOT,
        input='\n'.join(kept)+'\n', text=True, capture_output=True, check=False)
    assert result.returncode == 1 and not result.stdout
    assert all((ROOT/p).is_file() for p in kept)
