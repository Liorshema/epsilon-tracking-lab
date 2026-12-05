"""Exercise native build job inheritance without compiling the plugins."""
import json
import os
from pathlib import Path
import runpy
from unittest.mock import patch

import pytest
from setuptools import Distribution, Extension
import yaml

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize('jobs', ['1', '3'])
def test_native_build_respects_cmake_job_environment(tmp_path, monkeypatch, jobs):
    executable = tmp_path / 'cmake'
    log = tmp_path / 'commands.jsonl'
    executable.write_text(
        '#!/usr/bin/env python3\n'
        'import json, os, sys\n'
        'with open(os.environ["BUILD_TEST_LOG"], "a") as stream:\n'
        ' json.dump({"args": sys.argv[1:], "jobs": os.environ.get('
        '"CMAKE_BUILD_PARALLEL_LEVEL"), "makeflags": os.environ.get("MAKEFLAGS")}, stream)\n'
        ' stream.write("\\n")\n'
    )
    executable.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('BUILD_TEST_LOG', str(log))
    monkeypatch.setenv('CMAKE_BUILD_PARALLEL_LEVEL', jobs)
    monkeypatch.setenv('MAKEFLAGS', '-j' + jobs)
    with patch('setuptools.setup'):
        namespace = runpy.run_path(str(ROOT / 'src/robot_simulation/setup.py'))
    builder = namespace['GazeboBuild'](Distribution())
    builder.build_temp = str(tmp_path / 'build')
    builder.build_lib = str(tmp_path / 'lib')
    for name in ('_actuator', '_dartsim_recovery'):
        builder.build_extension(Extension('robot_simulation.gazebo.' + name, []))
    commands = [json.loads(row) for row in log.read_text().splitlines()]
    builds = [row for row in commands if '--build' in row['args']]
    assert len(builds) == 2
    for row in builds:
        assert row['jobs'] == jobs
        assert row['makeflags'] == '-j' + jobs
        if '--parallel' in row['args']:
            assert row['args'][row['args'].index('--parallel') + 1] == jobs
        assert not any(arg.startswith('-j') for arg in row['args'])


def test_docker_build_job_contract():
    docker = (ROOT / 'Dockerfile').read_text()
    compose = yaml.safe_load((ROOT / 'compose.yaml').read_text())
    assert 'ARG BUILD_JOBS=1' in docker
    assert 'CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS}' in docker
    assert 'MAKEFLAGS=-j${BUILD_JOBS}' in docker
    assert 'colcon build --merge-install --executor sequential' in docker
    assert '--parallel-workers' not in docker
    assert compose['services']['testbed']['build']['args']['BUILD_JOBS'] == '${TESTBED_BUILD_JOBS:-1}'
