"""Audit paired initial states, source provenance, budgets, and actual outcomes."""
import argparse
import collections
import json
from pathlib import Path
import statistics

from experience import pair_satisfied, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('batch', type=Path)
    parser.add_argument('--verify-videos', action='store_true')
    args = parser.parse_args()
    batch = json.loads((args.batch/'batch.json').read_text())
    rows, paired = [], collections.defaultdict(list)
    audit_errors = []
    videos = 0
    for entry in batch['cases']:
        directory = args.batch/entry['case']
        result_path = directory/'result.json'
        if not result_path.exists():
            audit_errors.append(entry['case']+': missing result')
            continue
        if sha(result_path) != entry['result_sha256']:
            audit_errors.append(entry['case']+': changed result')
        result = json.loads(result_path.read_text())
        for name, expected in result['artifact_hashes'].items():
            path = directory/name
            if not path.exists() or sha(path) != expected:
                audit_errors.append(entry['case']+': changed artifact '+name)
        if result['source_hashes'] != {k: v for k, v in batch['source_hashes'].items() if k.endswith('.py')}:
            audit_errors.append(entry['case']+': code mismatch')
        if result['reference_hashes'] != batch['reference_hashes']:
            audit_errors.append(entry['case']+': reference mismatch')
        if result.get('library_sha256') != batch['library_hashes'].get(result['condition']):
            audit_errors.append(entry['case']+': library mismatch')
        initial = result.get('initial_state', {})
        if not initial.get('exact_numeric_match') or not initial.get('model_visible_object_positions_equal'):
            audit_errors.append(entry['case']+': initial state mismatch')
        rounds = result.get('harness_rounds', [])
        usage = result.get('model_usage', {})
        budget = result['common_budgets']
        tools = result.get('harness_outcome', {}).get('robot_tool_calls', 0)
        if len(rounds) > budget['harness']['max_rounds'] or tools > budget['harness']['max_tool_calls'] or usage.get('call_count', 0) > budget['max_model_calls']:
            audit_errors.append(entry['case']+': budget violation')
        independent_success = bool(result.get('terminal_samples')) and all(
            t['passed'] for sample in result.get('terminal_samples', []) for t in sample['targets'])
        if result['status'] == 'completed' and independent_success != result['success']:
            audit_errors.append(entry['case']+': final verdict mismatch')
        if args.verify_videos:
            import imageio.v2 as imageio
            reader = imageio.get_reader(directory/'rollout.mp4')
            count = sum(1 for _ in reader)
            reader.close()
            if count != result.get('video_frames'):
                audit_errors.append(entry['case']+': video length mismatch')
            videos += 1
        duplicate = sum(a.get('physical_dispatch', True) and bool(a.get('intent')) and pair_satisfied(a['before'], a['intent'])
                        for a in result.get('observed_actions', []))
        if sum(bool(a.get('physical_dispatch')) for a in result.get('observed_actions', [])) != tools:
            audit_errors.append(entry['case']+': physical dispatch ledger mismatch')
        row = {'case': result['case'], 'task': result['task'], 'seed': result['seed'],
               'scenario': result['scenario'], 'condition': result['condition'],
               'status': result['status'], 'success': bool(result['success']),
               'first_success': bool(rounds and rounds[0]['success']),
               'rounds': len(rounds), 'tool_calls': tools,
               'model_calls': usage.get('call_count', 0),
               'input_tokens': usage.get('input_tokens', 0),
               'output_tokens': usage.get('output_tokens', 0),
               'wall_seconds': result['wall_seconds'], 'repeated_satisfied_actions': duplicate,
               'experience_rounds': result.get('round_modes', []).count('verified_experience'),
               'experience_fallbacks': result.get('experience_fallbacks', 0),
               'physically_rechecked_skips': result.get('physically_rechecked_skips', 0),
               'injected_faults': result.get('fault_injected', 0),
               'fixture_sha256': initial.get('fixture_sha256')}
        rows.append(row)
        paired[(row['task'], row['seed'], row['scenario'])].append(row)
    for key, cases in paired.items():
        if len(cases) != len(batch['conditions']) or len({x['condition'] for x in cases}) != len(cases):
            audit_errors.append(str(key)+': incomplete comparison')
        if len({x['fixture_sha256'] for x in cases}) != 1:
            audit_errors.append(str(key)+': unpaired initial states')
    def aggregate(selected):
        first_failed = [r for r in selected if not r['first_success']]
        return {'episodes': len(selected), 'successes': sum(r['success'] for r in selected),
                'first_round_successes': sum(r['first_success'] for r in selected),
                'first_round_failures': len(first_failed),
                'recovered': sum(r['success'] for r in first_failed),
                'errors': sum(r['status'] != 'completed' for r in selected),
                'model_calls_total': sum(r['model_calls'] for r in selected),
                'model_calls_mean': statistics.mean(r['model_calls'] for r in selected),
                'input_tokens_total': sum(r['input_tokens'] for r in selected),
                'output_tokens_total': sum(r['output_tokens'] for r in selected),
                'wall_seconds_mean': statistics.mean(r['wall_seconds'] for r in selected),
                'robot_tool_calls_total': sum(r['tool_calls'] for r in selected),
                'repeated_satisfied_actions': sum(r['repeated_satisfied_actions'] for r in selected),
                'experience_fallbacks': sum(r['experience_fallbacks'] for r in selected),
                'physically_rechecked_skips': sum(r['physically_rechecked_skips'] for r in selected),
                'experience_rounds': sum(r['experience_rounds'] for r in selected)}
    grouped = {}
    for condition in batch['conditions']:
        for subset in ['all', 'natural', 'stress']:
            selected = [r for r in rows if r['condition'] == condition and
                (subset == 'all' or (r['scenario'] == 'natural') == (subset == 'natural'))]
            if selected: grouped[condition+':'+subset] = aggregate(selected)
    paired_comparisons = {}
    for condition in ['memory_small', 'memory_large']:
        pairs = []
        for cases in paired.values():
            by = {r['condition']: r for r in cases}
            if condition in by and 'feedback' in by and by[condition]['scenario'] != 'natural':
                pairs.append((by['feedback'], by[condition]))
        if pairs:
            paired_comparisons[condition+'_versus_feedback_stress'] = {
                'paired_cases': len(pairs),
                'improved': sum(not a['success'] and b['success'] for a, b in pairs),
                'regressed': sum(a['success'] and not b['success'] for a, b in pairs),
                'success_difference': sum(int(b['success'])-int(a['success']) for a, b in pairs),
                'model_calls_difference': sum(b['model_calls']-a['model_calls'] for a, b in pairs)}
    report = {'complete': batch['complete'], 'audit_errors': audit_errors,
              'episodes': len(rows), 'videos_decoded': videos,
              'unique_task_layouts': len({(r['task'], r['seed']) for r in rows}),
              'grouped': grouped, 'paired_comparisons': paired_comparisons, 'rows': rows,
              'scope': 'Same four task families and three synthetic stress types; held-out layouts only. '
                       'No unseen-task, real-robot, RGB-only, weight-training, or ASPIRE-replication claim.'}
    (args.batch/'analysis.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}, indent=2))
    return 0 if batch['complete'] and not audit_errors else 2


if __name__ == '__main__':
    raise SystemExit(main())
