"""Authoring must preserve both loader-supported system representations."""
from test_support.catalog import historical_share
from copy import deepcopy
from pathlib import Path

import pytest

from robot_configuration.yaml_loader import load_yaml
from robot_experiments.authoring import ExperimentAuthor
from test_support.catalog import HistoricalCatalog as ExperimentCatalog
from robot_experiments.configuration import materialize_run

SRC = Path(__file__).resolve().parents[2]


def share(package):
    return historical_share(package, SRC)


@pytest.fixture(scope='module')
def configurations(tmp_path_factory):
    root = tmp_path_factory.mktemp('resolved_authoring')
    catalog = ExperimentCatalog(root / 'catalog.yaml', share)
    catalog.initialize()
    source = catalog.get('EXP-NOMINAL')
    spec = catalog.prepare('EXP-NOMINAL')
    directory = root / 'frozen'
    directory.mkdir()
    frozen = materialize_run(spec['variants'][0], 42, directory, share, spec['runtime'])
    manifest = load_yaml(frozen['system_path'])
    assert 'reference' not in manifest['control'] and 'adapter' not in manifest['control']
    definition = deepcopy(source['definition'])
    definition['experiment']['variants'] = [
        {'name': spec['variants'][0]['name'], 'system_config': str(frozen['system_path'])}]
    catalog.create('EXP-RESOLVED', 'Resolved source', definition)
    return catalog


def draft(base):
    return {'schema_version': 1, 'experiment': {
        'id': 'EXP-EDITED', 'name': 'Edited', 'base_case': base, 'base_variant': 'imm'}}


def materialized(catalog, spec, directory):
    directory.mkdir()
    return materialize_run(spec['variants'][0], 42, directory, catalog.share, spec['runtime'])


@pytest.mark.parametrize('base', ['EXP-NOMINAL', 'EXP-RESOLVED'])
@pytest.mark.parametrize('explicit', [False, True])
def test_unchanged_reference_preview_validation_preserves_effective_configuration(
    configurations, tmp_path, base, explicit,
):
    catalog = configurations
    before = catalog.path.read_bytes()
    author = ExperimentAuthor(catalog)
    value = draft(base)
    if explicit:
        value['experiment']['components'] = {
            'reference_policy': 'radial', 'reference_geometry': 'sphere'}
    compiled = author.compile(value)
    spec = author.validate(compiled)
    preview = author.preview(value)
    assert preview['components']['reference_policy']['id'] == 'radial'
    assert preview['components']['reference_geometry']['id'] == 'sphere'
    original = materialized(catalog, catalog.prepare(base), tmp_path / 'original')
    edited = materialized(catalog, spec, tmp_path / 'edited')
    assert original['comparison_contract'] == edited['comparison_contract']
    assert original['scientific_conditions'] == edited['scientific_conditions']
    assert catalog.path.read_bytes() == before


@pytest.fixture
def extended_references(monkeypatch):
    """Trusted test registrations exercise real edits; deployed models are unchanged."""
    import robot_bringup.factory.system_configuration as system
    import robot_experiments.components as components
    from robot_control.factory.project_components import create_project_registries
    from robot_control.tracking.radial_direction_policy import RadialDirectionPolicy
    from robot_models.reference.geometry.sphere_reference import SphereReference

    def registries():
        result = create_project_registries()
        for family, source, builder in (
            ('policy', 'radial', RadialDirectionPolicy), ('geometry', 'sphere', SphereReference)):
            detail = result[family].describe(source)
            result[family].register('alternate_' + source, builder, defaults=detail['defaults'],
                                    schema=detail['schema'], capabilities=detail['capabilities'])
        return result

    monkeypatch.setattr(system, 'create_project_registries', registries)
    monkeypatch.setattr(components, 'create_project_registries', registries)


@pytest.mark.parametrize('base', ['EXP-NOMINAL', 'EXP-RESOLVED'])
@pytest.mark.parametrize('slots', [('reference_policy',), ('reference_geometry',),
                                  ('reference_policy', 'reference_geometry')])
def test_reference_selection_edit_builds_saves_and_reloads_complete_manifest(
    configurations, extended_references, tmp_path, base, slots,
):
    catalog = configurations
    original = deepcopy(catalog.get(base))
    value = draft(base)
    value['experiment']['id'] = 'EXP-EDIT-' + base + '-' + '-'.join(slots).upper()
    inherited = {'reference_policy': 'radial', 'reference_geometry': 'sphere'}
    selected = {slot: 'alternate_' + inherited[slot] for slot in slots}
    value['experiment']['components'] = selected
    author = ExperimentAuthor(catalog)
    preview = author.preview(value)
    for slot, choice in {**inherited, **selected}.items():
        assert preview['components'][slot]['id'] == choice
    record = author.save(value)
    spec = catalog.prepare(record['id'], 1)
    result = materialized(catalog, spec, tmp_path / 'reload')
    parameters = result['plan']['control_parameters']
    assert parameters['reference_policy_type'] == selected.get('reference_policy', 'radial')
    assert parameters['reference_geometry_type'] == selected.get('reference_geometry', 'sphere')
    baseline = materialized(catalog, catalog.prepare(base), tmp_path / 'baseline')
    expected = deepcopy(baseline['scientific_conditions'])
    expected['controller_parameters'].update(
        {slot + '_type': choice for slot, choice in selected.items()})
    assert result['comparison_contract'] == baseline['comparison_contract']
    assert result['scientific_conditions'] == expected
    assert catalog.get(base) == original


@pytest.mark.parametrize('base', ['EXP-NOMINAL', 'EXP-RESOLVED'])
def test_unknown_reference_remains_rejected_without_catalog_changes(configurations, base):
    catalog = configurations
    before = catalog.path.read_bytes()
    value = draft(base)
    value['experiment']['components'] = {'reference_policy': 'unknown_reference'}
    with pytest.raises(ValueError, match='experiment.components.reference_policy'):
        ExperimentAuthor(catalog).preview(value)
    assert catalog.path.read_bytes() == before
