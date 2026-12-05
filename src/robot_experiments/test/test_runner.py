"""Interrupted workflows keep partial evidence and restore private session state."""
from test_support.catalog import historical_share
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

from robot_experiments.configuration import load_experiment
from robot_experiments.execution import RunFailure
from robot_experiments import recording,runner

SRC=Path(__file__).resolve().parents[2]
SHARE=lambda name: historical_share(name, SRC)

def test_startup_failure_persists_status_cleanup_and_environment(tmp_path,monkeypatch):
    """Even failed startup retains the effective, seeded sensing configuration."""
    spec = load_experiment(historical_share('robot_experiments', SRC) / 'config/nominal.yaml', SHARE)

    class Recorder:
        def __init__(self, context, path):
            self.streams = {}
            self.availability = {}
            self.events = []
            self.closed = False

        def spin_once(self, timeout):
            pass

        def close(self):
            self.closed = True

    class Process:
        stopped = 0

        def __init__(self, command, env, log):
            self.log = log

        def start(self):
            self.log.write_text('failed startup\n')
            return self

        def stop(self, grace):
            Process.stopped += 1
            return {'survivors': [], 'returncode': 7}

    def fail(*args, **kwargs):
        raise RunFailure('readiness_timeout', {'clock': 0})

    monkeypatch.setattr(recording, 'Recorder', Recorder)
    monkeypatch.setattr(runner, 'OwnedLaunch', Process)
    monkeypatch.setattr(runner, 'run_window', fail)
    monkeypatch.setattr(runner, '_git', lambda: {'revision': 'test'})
    before = {k: os.environ.get(k) for k in
              ['ROS_DOMAIN_ID', 'GZ_PARTITION', 'GZ_IP', 'ROS_LOG_DIR']}
    result = runner.run_one(spec, spec['variants'][0], 917, tmp_path / 'run', SHARE)
    status = json.loads((tmp_path / 'run/status.json').read_text())
    assert status['execution_status'] == 'failed' and status['error']['code'] == 'readiness_timeout'
    assert Process.stopped == 1 and status['cleanup']['survivors'] == []
    assert status['acceptance'] is None
    metadata = json.loads((tmp_path / 'run/metadata.json').read_text())
    assert metadata['launch_command'] == [
        sys.executable, shutil.which('ros2'), 'launch', 'robot_bringup',
        'closed_loop.launch.py', f'system_config:={tmp_path / "run/inputs/system.yaml"}',
    ]
    assert (tmp_path / 'run/resolved_configuration.json').exists()
    resolved = json.loads((tmp_path / 'run/resolved_configuration.json').read_text())
    sources = resolved['system']['sensor_inventory']['sources']
    assert sources['target_position']['simulated_effects']['random_seed'] == 917
    assert sources['imu']['producer']['configured'] is False
    assert sources['imu']['fusion']['subscription_configured'] is True
    assert result['artifacts'] == 'runs/run'
    assert {k: os.environ.get(k) for k in before} == before


@pytest.mark.parametrize('registered', [False, True], ids=['baseline', 'registered-model'])
def test_runner_ros_cli_child_validates_in_the_preflight_interpreter(tmp_path, monkeypatch, registered):
    """A foreign CLI shebang must not switch Python during deployment validation.

    Execute the installed ROS CLI and real plan validation, but return no launch
    actions: this probe starts no ROS nodes or simulator.
    """
    from robot_control.factory.project_configuration import configured_control
    from robot_control.learning import ErrorContract, ModelSpec
    from robot_control.residual_models import register_model
    from robot_configuration.yaml_loader import load_yaml

    spec = load_experiment(historical_share('robot_experiments', SRC) / 'config/nominal.yaml', SHARE)
    spec['runtime']['enable_actuation'] = False
    spec['variants'][0]['plan']['runtime']['publish_commands'] = False
    if registered:
        plan = spec['variants'][0]['plan']
        control = configured_control(plan['control_parameters'],
                                     load_yaml(plan['description_path']), plan['strategy'])
        model_spec = ModelSpec(ErrorContract(control['controller']['task']['type'],
            ('radial_error_m',), ('m',), 'integration fixture', 'odom', .2),
            ('radial_error_m',), ('m',))
        model = register_model(tmp_path / 'models', identifier='launch-fixture', version='1',
            role='online', implementation='mean_residual_fixture', spec=model_spec,
            files={}, parameters={}, provenance={'kind':'integration_fixture'},
            dependencies={'adaptive-tracking-research-fixtures':'0.1.0'})
        settings = dict(enabled=True, shadow=True, offline=None, online=model,
                        match_tolerance_s=.05, pending_ttl_s=10., max_pending=8)
        spec['variants'][0]['owner_overrides'] = {
            'control': {'residual_learning_configuration': json.dumps(settings)}}

    actual_cli = shutil.which('ros2')
    assert actual_cli is not None, 'Source the ROS installation before running this test'
    probe = tmp_path / 'child.json'
    launch = tmp_path / 'probe.launch.py'
    launch.write_text('''import json, sys
from pathlib import Path
from importlib.metadata import version
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from robot_bringup.factory.system_configuration import load_system_configuration

def validate(context):
    plan = load_system_configuration(LaunchConfiguration('system_config').perform(context),
        lambda name: Path(get_package_share_directory(name)))
    settings = json.loads(plan['control_parameters']['residual_learning_configuration'])
    data = {'python': sys.executable, 'enabled': settings['enabled'],
            'dependency': version('adaptive-tracking-research-fixtures') if settings['enabled'] else None}
    Path(''' + repr(str(probe)) + ''').write_text(json.dumps(data))
    return []

def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('system_config'), OpaqueFunction(function=validate)])
''')
    cli_directory = tmp_path / 'child-cli'
    cli_directory.mkdir()
    cli = cli_directory / 'ros2'
    # Replace only deployment actions; preserve the real CLI and actual materialized input.
    cli.write_text('#!/usr/bin/false\nimport runpy, sys\n'
                   f'sys.argv = [{actual_cli!r}, "launch", {str(launch)!r}, sys.argv[-1]]\n'
                   f'runpy.run_path({actual_cli!r}, run_name="__main__")\n')
    cli.chmod(0o755)
    monkeypatch.setenv('PATH', str(cli_directory) + os.pathsep + os.environ['PATH'])
    monkeypatch.setattr(recording, 'Recorder', lambda *args: SimpleNamespace(
        streams={}, availability={}, events=[], spin_once=lambda timeout: None, close=lambda: None))

    def finish_probe(process, recorder, **kwargs):
        process.process.wait(timeout=30)
        raise RunFailure('diagnostic_probe_finished')

    monkeypatch.setattr(runner, 'run_window', finish_probe)
    monkeypatch.setattr(runner, '_git', lambda: {'revision':'isolated-test'})
    runner.run_one(spec, spec['variants'][0], 42, tmp_path / 'run', SHARE)
    status = json.loads((tmp_path / 'run/status.json').read_text())
    assert status['error']['code'] == 'diagnostic_probe_finished', status
    assert status['cleanup']['returncode'] == 0, (tmp_path / 'run/launch.log').read_text()
    assert status['cleanup']['survivors'] == []
    child = json.loads(probe.read_text())
    assert child == {'python':sys.executable, 'enabled':registered,
                     'dependency':'0.1.0' if registered else None}

def test_compute_only_does_not_wait_for_unpublished_commands():
 plan={'runtime':{'publish_commands':False}}
 assert 'command' not in runner.required_streams(plan,False)
 assert 'actuation' not in runner.required_streams(plan,False)
 plan['runtime']['publish_commands']=True
 assert 'command' in runner.required_streams(plan,True)
 assert 'actuation' in runner.required_streams(plan,True)

def test_interrupt_aborts_study_even_with_continue_policy(tmp_path,monkeypatch):
 spec=load_experiment(historical_share('robot_experiments', SRC) / 'config/paired_prediction.yaml',SHARE,tmp_path)
 calls=[]
 def interrupted(spec,variant,seed,path,share):
  calls.append(variant['name'])
  return {'variant':variant['name'],'seed':seed,'execution_status':'failed','acceptance':None,
  'comparison_contract':'same','metrics':{},'artifacts':'runs/failure',
  'status':{'error':{'type':'KeyboardInterrupt','code':'interrupted'}}}
 monkeypatch.setattr(runner,'run_one',interrupted)
 _,code=runner.run_experiment(spec,SHARE)
 assert code==1 and calls==['imm']
