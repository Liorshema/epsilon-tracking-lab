"""The single source notebook executes in real isolated kernels, never historic data."""
import json
import os
from pathlib import Path
import re
import sys

import nbformat
from nbclient import NotebookClient
import pytest

from ml_workspace.test.test_datasets import dataset

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('real_export', [False, True])
def test_gp_notebook_clean_kernel_end_to_end(dataset, monkeypatch, tmp_path, real_export):
    path = ROOT/'ml_workspace/notebooks/gaussian_process_demo.ipynb'
    source = path.read_bytes()
    notebook = nbformat.read(path, as_version=4)
    assert all(not c.get('outputs') and c.get('execution_count') is None
               for c in notebook.cells if c.cell_type == 'code')
    output = tmp_path/'demonstration'
    monkeypatch.setenv('ML_DEMO_OUTPUT', str(output))
    if real_export:
        from ml_workspace.test.test_physical_features import contexts, exported
        run = exported(dataset, contexts((10.,10.3,10.6,10.9)))
        before = {p:p.read_bytes() for p in run.path.rglob('*') if p.is_file()}
        monkeypatch.setenv('ML_DEMO_REAL_RUN', str(run.path))
    else:
        monkeypatch.delenv('ML_DEMO_REAL_RUN', raising=False)
    execute(notebook)
    assert source == path.read_bytes()
    report = json.loads((output/'report.json').read_text())
    assert report['kind'] == 'synthetic_offline_forecasting_only'
    assert report['replayed_forecasts'] > 0
    assert len(report['selected_metrics']) == 3
    for metric in report['selected_metrics']:
        assert metric['sample_count'] == 388
        assert metric['rmse'] >= 0 and metric['mae'] >= 0
        assert 0 <= metric['raw_95_coverage'] <= 1
    assert len(list((output/'models').glob('*/*/manifest.json'))) == 2
    assert (output/'future_forecasts.png').is_file() and (output/'forecast_errors.png').is_file()
    # Both frozen validation selections remain visible, including the negative vector result.
    import numpy as np
    import pandas as pd
    metrics = pd.read_csv(output/'metrics.csv')
    scalar = report['scalar_metrics'][0]
    scalar_name = report['scalar_model']
    radial = metrics[(metrics.run_id == 'pooled') & (metrics.component == 'radial_error_m')].set_index('model')
    assert report['replayed_forecasts'] == 400
    assert scalar_name == 'GP radial + rate'
    assert report['selected_model'] == 'GP three errors'
    assert scalar['sample_count'] == 388
    assert scalar['rmse'] == pytest.approx(radial.loc[scalar_name, 'rmse'])
    for baseline, field in [('Persistence', 'rmse_change_vs_persistence_pct'),
                            ('Taylor', 'rmse_change_vs_taylor_pct'),
                            ('Linear-'+scalar_name, 'rmse_change_vs_linear_pct')]:
        expected = 100*(1-scalar['rmse']/radial.loc[baseline, 'rmse'])
        assert scalar[field] == pytest.approx(expected)
    vector = report['selected_metrics'][0]
    assert vector['rmse_change_vs_persistence_pct'] < 0
    for name in ['radial_forecasts.png', 'radial_forecast_errors.png', 'radial_rmse.png']:
        assert (output/name).is_file()
    forecasts = pd.read_csv(output/'scalar_forecasts.csv')
    assert len(forecasts) == 388
    assert set(forecasts.run_id) == {'synthetic-301', 'synthetic-302'}
    assert np.sqrt(np.mean((forecasts.gp-forecasts.observed)**2)) == pytest.approx(scalar['rmse'])
    assert (forecasts.label_time >= forecasts.source_time+.25-1e-12).all()
    comparison = pd.read_csv(output/'radial_comparison.csv').set_index('model')
    pd.testing.assert_series_equal(comparison.rmse.sort_index(), radial.rmse.sort_index(), check_names=False)
    # Actual plotted scalar line data uses the full predeclared trajectory and existing forecasts.
    scalar_cell = next(c for c in notebook.cells if c.cell_type == 'code'
                       and "fig.savefig(OUTPUT/'radial_forecasts.png'" in c.source)
    assert 'predictions[scalar_name]' in scalar_cell.source
    assert 'PLOT_TRAJECTORY' in scalar_cell.source
    assert '.predict(' not in scalar_cell.source  # reuse the held-out means already evaluated
    if real_export:
        info = json.loads((output/'real-inspection/metadata.json').read_text())
        assert info['alignment']['context_mode'] == 'context'
        assert info['alignment']['coverage']['issued'] > 0
        assert info['alignment']['coverage']['labels_available'] > 0
        assert before == {p:p.read_bytes() for p in before}
    evidence = os.environ.get('ML_NOTEBOOK_EVIDENCE')
    if evidence:
        target=Path(evidence)/('demo-with-export.ipynb' if real_export else 'demo-synthetic.ipynb')
        nbformat.write(notebook, target)


def execute(notebook):
    client = NotebookClient(notebook, timeout=120, resources={'metadata': {'path': str(ROOT)}})
    client.km = client.create_kernel_manager()
    client.km.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    client.execute()
    assert not any(o.output_type == 'error' for c in notebook.cells
                   if c.cell_type == 'code' for o in c.outputs)


def test_default_demo_uses_temporary_artifacts_not_active_store(monkeypatch, tmp_path):
    monkeypatch.delenv('ML_DEMO_OUTPUT', raising=False)
    monkeypatch.delenv('ML_DEMO_REAL_RUN', raising=False)
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path/'active'))
    book = nbformat.read(ROOT/'ml_workspace/notebooks/gaussian_process_demo.ipynb', as_version=4)
    execute(book)
    text = ''.join(o.get('text','') for c in book.cells if c.cell_type == 'code' for o in c.outputs)
    match = re.search(r'Evidence saved under (.+)', text)
    assert match
    assert not Path(match.group(1).strip()).exists()  # kernel shutdown closes TemporaryDirectory
    assert not (tmp_path/'active/adaptive_tracking').exists()
