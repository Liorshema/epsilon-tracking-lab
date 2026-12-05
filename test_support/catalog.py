"""Test-only compatibility Catalog and package resources; never installed.

Reuse current resource definitions and the real Catalog implementation. Historical
identities/revisions are independent of the single shipped product experiment.
"""
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import yaml

from robot_experiments.catalog import ExperimentCatalog, package_share

_directories = {}
_packages = set()
_ROOT = Path(__file__).resolve().parents[1]
_TEMP_ROOT = Path(gettempdir())


def historical_share(package, source=None):
    source = source or (_ROOT / 'src')
    original = Path(source(package) if callable(source) else source / package)
    if package != 'robot_experiments' or original in _packages:
        return original
    key = original.resolve()
    if key not in _directories:
        temporary = TemporaryDirectory(prefix='catalog-regression-', dir=_TEMP_ROOT)
        directory = Path(temporary.name) / package
        directory.mkdir()
        for path in original.iterdir():
            if path.name not in {'config', 'examples'}:
                (directory / path.name).symlink_to(path, target_is_directory=path.is_dir())
        for name in ('config', 'examples'):
            (directory / name).mkdir()
            for path in (original / name).iterdir():
                if path.name not in {'experiments.yaml', 'tracking.yaml'}:
                    (directory / name / path.name).symlink_to(path, target_is_directory=path.is_dir())
        state = yaml.safe_load((original / 'config/experiments.yaml').read_text())
        state.pop('initialization', None)
        state.update(yaml.safe_load(Path(__file__).with_name('catalog_history.yaml').read_text()))
        (directory / 'config/experiments.yaml').write_text(yaml.safe_dump(state, sort_keys=False))
        (directory / 'examples/tracking.yaml').write_bytes(Path(__file__).with_name('tracking.yaml').read_bytes())
        _directories[key] = (temporary, directory)
        _packages.add(directory)
    return _directories[key][1]


class HistoricalCatalog(ExperimentCatalog):
    """Inject fixtures through public resource lookup; do not override validation."""

    def __init__(self, path=None, share=None):
        source = share or package_share
        original = Path(source('robot_experiments')) / 'config/experiments.yaml'
        shipped = _ROOT / 'src/robot_experiments/config/experiments.yaml'
        if path is not None and Path(path).resolve() in {original.resolve(), shipped.resolve()}:
            path = None
        super().__init__(path, lambda package: historical_share(package, source))
