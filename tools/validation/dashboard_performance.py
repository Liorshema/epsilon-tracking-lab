#!/usr/bin/env python3
"""Single-pass, read-only Dashboard operation timings. Never starts or saves a Run."""
import argparse
from contextlib import ExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from unittest.mock import patch

# Use this checkout's Python sources and the existing built ROS interfaces.
ROOT = Path(__file__).resolve().parents[2]
for package in (ROOT/'src').iterdir():
    if (package/package.name/'__init__.py').is_file():
        sys.path.insert(0, str(package))

OPERATIONS = ('list_experiments', 'begin_draft', 'validate_experiment',
              'preview_experiment', 'validated_preview', 'get_session_comparison',
              'scenario_names', 'read_run_results', 'build_results_view')


def sha256(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path,
                        default=Path(os.environ.get('XDG_DATA_HOME', Path.home()/'.local/share'))/'adaptive_tracking')
    parser.add_argument('--catalog', type=Path)
    parser.add_argument('--experiment', help='Existing actual Catalog ID, not a projected legacy Scenario')
    parser.add_argument('--revision', type=int)
    parser.add_argument('--session', help='Existing Session UUID; never created by this script')
    parser.add_argument('--run', help='Existing Run UUID')
    parser.add_argument('--result-root', type=Path, action='append', default=[])
    parser.add_argument('--operations', nargs='+', choices=OPERATIONS, default=list(OPERATIONS))
    parser.add_argument('--list-inputs', action='store_true', help='List IDs only; do not time operations')
    args = parser.parse_args(argv)
    file = (args.catalog or args.data_dir/'catalog.yaml').expanduser().resolve()
    if not file.is_file():
        parser.error('Catalog must already exist; this benchmark never initializes it')
    if not args.list_inputs and not args.experiment:
        parser.error('--experiment is required (use --list-inputs to discover existing IDs)')
    from robot_experiments.backend import ExperimentBackend
    from robot_experiments.catalog import ExperimentCatalog
    import robot_experiments.catalog as catalog_module
    import robot_experiments.components as components
    from robot_dashboard.forms import begin_draft
    from robot_dashboard.results import results_view, scenario_names

    catalog = ExperimentCatalog(file)
    api = ExperimentBackend(args.data_dir, catalog=catalog, result_roots=args.result_root)
    if args.list_inputs:
        print(json.dumps({'experiments':api.list_experiments(), 'sessions':api.list_sessions(limit=1000),
                          'runs':api.list_runs(limit=20)}, indent=2))
        return 0
    source = catalog.get(args.experiment, args.revision)
    if source['definition']['schema_version'] != 1:
        parser.error('Choose a schema-1 Experiment for Lab authoring timings')
    variants = source['definition']['experiment']['variants']
    if len(variants)!=1:
        parser.error('Choose a single-variant saved Experiment for comparable Lab timings')
    variant = variants[0]['name']
    draft = api.new_draft('EXP-PERFORMANCE-PROBE', 'Unsaved performance probe', source['id'],
                          base_revision=source['revision'], base_variant=variant)
    draft['experiment']['comparison']=None
    watched = [file]
    if args.session:
        watched.append(api.directory/'sessions'/(args.session+'.json'))
    input_hashes = {str(p):sha256(p) for p in watched}
    combined_supported = 'include_preview' in inspect.signature(api.validate_experiment).parameters

    def combined():
        if combined_supported:
            return api.validate_experiment(draft, include_preview=True)
        checked = api.validate_experiment(draft)
        if checked['valid']:
            return {**checked, 'preview':api.preview_experiment(draft)}
        return checked

    # begin_draft uses Create from the pinned base, so it also supports historical
    # revisions without writing a new revision or changing any saved policy.
    operations = {
        'list_experiments':api.list_experiments,
        'begin_draft':lambda:begin_draft(api, source['id'], source['revision'], variant,
                                        'create', 'EXP-PERFORMANCE-PROBE', 'Unsaved performance probe'),
        'validate_experiment':lambda:api.validate_experiment(draft),
        'preview_experiment':lambda:api.preview_experiment(draft),
        'validated_preview':combined,
        'get_session_comparison':lambda:api.get_session_comparison(args.session),
        'scenario_names':lambda:scenario_names(api),
        'read_run_results':lambda:api.get_run_results(args.run),
        'build_results_view':lambda:results_view(api, args.run),
    }
    rows=[]
    for name in args.operations:
        if (name=='get_session_comparison' and not args.session) or (
                name in ('read_run_results','build_results_view') and not args.run):
            rows.append({'operation':name, 'status':'SKIPPED — supply --session or --run'})
            continue
        counts={'catalog_reads':0, 'catalog_read_calls':0, 'registry_builds':0, 'run_scans':0}
        load, read = catalog_module.load_yaml, catalog._read
        build, scan = components.create_project_registries, api._run_paths
        def load_counted(path, *a, **k):
            if Path(path).resolve()==file:
                counts['catalog_reads']+=1
            return load(path,*a,**k)
        def read_counted():
            counts['catalog_read_calls']+=1
            return read()
        def build_counted(*a, **k):
            counts['registry_builds']+=1
            return build(*a,**k)
        def scan_counted():
            counts['run_scans']+=1
            return scan()
        with ExitStack() as stack:
            stack.enter_context(patch.object(catalog_module,'load_yaml',load_counted))
            stack.enter_context(patch.object(catalog,'_read',read_counted))
            stack.enter_context(patch.object(components,'create_project_registries',build_counted))
            stack.enter_context(patch.object(api,'_run_paths',scan_counted))
            started=time.perf_counter()
            try:
                value=operations[name]()
                if isinstance(value,dict) and value.get('valid') is False:
                    raise ValueError('; '.join(value.get('errors',[])))
                row={'operation':name, 'status':'completed'}
            except Exception as error:
                row={'operation':name, 'status':'failed', 'error':type(error).__name__+': '+str(error)}
            row.update(seconds=time.perf_counter()-started, **counts)
            rows.append(row)
    after = {str(p):sha256(p) for p in watched}
    def git(*command):
        return subprocess.check_output(['git','-C',str(ROOT),*command], text=True).strip()
    print(json.dumps({'schema_version':1, 'git':{'branch':git('branch','--show-current'),
        'commit':git('rev-parse','HEAD'), 'status':git('status','--short')},
        'python':sys.version, 'platform':platform.platform(), 'catalog':str(file),
        'experiment':{k:source[k] for k in ('id','revision','sha256')},
        'session':args.session, 'run':args.run,
        'validated_preview_path':'one-pass' if combined_supported else 'legacy-validate-then-preview',
        'input_hashes_before':input_hashes, 'input_hashes_after':after,
        'inputs_unchanged':input_hashes==after,
        'policy':'one pass, no warmup, no writes/saves/launches; time includes count instrumentation; '
                 'catalog_reads counts actual Catalog-owner YAML parses, not scoped _read cache hits '
                 'or other configuration-owner reads', 'operations':rows}, indent=2))
    return 1 if input_hashes!=after or any(r['status']=='failed' for r in rows) else 0


if __name__=='__main__':
    raise SystemExit(main())
