"""Bounded learning/pilot/evaluation batches, with immutable sources and results."""
import argparse
import concurrent.futures
import itertools
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time

from experience import build_library, sha


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=['learning', 'pilot', 'evaluation'], required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--workers', type=int, choices=[1, 2, 4], default=2)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    root = args.root.resolve()
    protocol = json.loads((source/'protocol.json').read_text())
    out = root/'runs'/args.run_name
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out/'source_snapshot'
    snapshot.mkdir()
    for path in source.iterdir():
        if path.is_file() and path.suffix in ['.py', '.json', '.txt']:
            shutil.copyfile(path, snapshot/path.name)
    frozen_sources = {p.name: sha(p) for p in source.glob('*.py')}
    frozen_sources['protocol.json'] = sha(source/'protocol.json')
    libraries = root/'libraries'
    selected = None
    if args.stage != 'learning':
        selected = {condition: libraries/(condition+'.json') for condition in ['memory_small', 'memory_large']}
        for path in selected.values():
            if not path.is_file(): raise ValueError('Build frozen learning libraries first')
    reference = Path(os.environ['CAP_REFERENCE'])
    manifest = {'stage': args.stage, 'run_name': args.run_name, 'started_unix': time.time(),
                'source_hashes': frozen_sources,
                'reference_hashes': {n: sha(reference/n) for n in
                    ['official_environment.py', 'official_lmp.py', 'local_completion_adapter.py']},
                'service_config_sha256': sha(os.environ['CAP_SERVICE_FILE']),
                'library_hashes': {k: sha(p) for k, p in (selected or {}).items()},
                'conditions': protocol['conditions'] if args.stage in ['evaluation', 'pilot'] else ['feedback'],
                'scenarios': protocol['learning_scenarios'] if args.stage == 'learning' else
                    (protocol['evaluation_scenarios'] if args.stage == 'evaluation' else protocol['development_scenarios']),
                'job_id': os.environ.get('SLURM_JOB_ID'), 'cases': []}
    groups = list(itertools.product([t['id'] for t in protocol['task_families']], protocol['seeds'][args.stage]))
    manifest['planned_cases'] = len(groups)*len(manifest['scenarios'])*len(manifest['conditions'])
    write(out/'batch.json', manifest)
    lock = threading.Lock()
    def group(task_seed):
        task, seed = task_seed
        for scenario in manifest['scenarios']:
            # Rotate order deterministically to reduce wall-time/server-load confounding.
            order = list(manifest['conditions'])
            random.Random(str(task_seed)+scenario).shuffle(order)
            for condition in order:
                if any(sha(source/name) != expected for name, expected in frozen_sources.items()):
                    raise RuntimeError('Source changed during batch')
                case = f'{task}_seed{seed}_{scenario}_{condition}'
                command = [sys.executable, str(source/'run_harness_case.py'), '--root', str(root),
                    '--task', task, '--seed', str(seed), '--scenario', scenario, '--condition', condition,
                    '--split', args.stage, '--run-name', args.run_name]
                if condition.startswith('memory_'):
                    command += ['--library', str(selected[condition])]
                entry = {'case': case, 'started_unix': time.time()}
                with (out/(case+'.log')).open('x') as log:
                    try:
                        proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=660)
                        entry['returncode'] = proc.returncode
                    except subprocess.TimeoutExpired:
                        entry['returncode'] = 124
                path = out/case/'result.json'
                if path.exists():
                    result = json.loads(path.read_text())
                    entry.update({k: result.get(k) for k in ['status', 'success', 'failure_kind',
                        'wall_seconds', 'round_modes', 'model_usage', 'harness_outcome', 'media_error']})
                    entry['result_sha256'] = sha(path)
                else:
                    entry.update(status='missing_result', success=False)
                with lock:
                    manifest['cases'].append(entry)
                    write(out/'batch.json', manifest)
                    print(json.dumps(entry), flush=True)
                if entry['returncode'] or entry['status'] != 'completed' or entry.get('media_error'):
                    raise RuntimeError('Infrastructure/incomplete case; preserve evidence and stop this batch: '+case)
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(group, item) for item in groups]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
                for other in futures: other.cancel()
    manifest['errors'] = errors
    manifest['finished_unix'] = time.time()
    manifest['complete'] = not errors and len(manifest['cases']) == manifest['planned_cases']
    if selected:
        if any(sha(p) != manifest['library_hashes'][k] for k, p in selected.items()):
            manifest['errors'].append('Frozen library changed')
            manifest['complete'] = False
    write(out/'batch.json', manifest)
    if not manifest['complete']:
        return 2
    if args.stage == 'learning':
        libraries.mkdir(exist_ok=False)
        paths = sorted(out.glob('*/result.json'))
        random.Random(protocol['sampling_seed']).shuffle(paths)
        for name, count in [('memory_small', protocol['small_demonstrations']),
                            ('memory_large', protocol['large_demonstrations'])]:
            if len(paths) != protocol['large_demonstrations']:
                raise RuntimeError('Unexpected demonstration count')
            build_library(paths[:count], libraries/(name+'.json'), protocol['seeds']['learning'])
        write(libraries/'freeze.json', {'source_batch': args.run_name,
            'source_batch_sha256': sha(out/'batch.json'), 'created_unix': time.time(),
            'libraries': {p.name: sha(p) for p in libraries.glob('memory_*.json')}})
    print(json.dumps({'complete': True, 'stage': args.stage, 'cases': len(manifest['cases'])}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
