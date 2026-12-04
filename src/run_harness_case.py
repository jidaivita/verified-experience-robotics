"""Isolated paired study of verified recovery experience; previous studies remain frozen."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import types

import imageio.v2 as imageio
import numpy as np
import pybullet as pb

REFERENCE = Path(os.environ['CAP_REFERENCE']).resolve()
sys.path.insert(0, str(REFERENCE))
from harness import Limits, ToolContractError, BudgetExceeded
from recovery_harness import RecoveryHarness
from experience import SkillLibrary, ground
import official_environment as official
import official_lmp
from local_completion_adapter import LocalCompletionAdapter


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=lambda x: x.tolist()))


def state():
    return [
        {'id': body, 'pose': pb.getBasePositionAndOrientation(body),
         'velocity': pb.getBaseVelocity(body),
         'joints': [pb.getJointState(body, j)[:2] for j in range(pb.getNumJoints(body))]}
        for body in [pb.getBodyUniqueId(i) for i in range(pb.getNumBodies())]
    ]


def numeric_state(rows):
    def flat(x):
        if isinstance(x, (list, tuple)):
            return [v for y in x for v in flat(y)]
        return [float(x)]
    return np.array([v for row in rows for field in ['id', 'pose', 'velocity', 'joints']
                     for v in flat(row[field])])


def check_target(env, block_name, bowl_name):
    a, b = env.get_obj_pos(block_name), env.get_obj_pos(bowl_name)
    block, bowl = env.obj_name_to_id[block_name], env.obj_name_to_id[bowl_name]
    xy = float(np.linalg.norm(a[:2] - b[:2]))
    speed = float(np.linalg.norm(pb.getBaseVelocity(block)[0]))
    contact = len(pb.getContactPoints(bodyA=block, bodyB=bowl))
    gripping = len(pb.getContactPoints(bodyA=block, bodyB=env.gripper.body))
    ee_distance = float(np.linalg.norm(env.get_ee_pos() - a))
    passed = (xy < .03 and .01 < a[2] < .10 and speed < .01 and contact > 0
              and gripping == 0 and ee_distance > .08)
    return {'block': block_name, 'target': bowl_name, 'xy_distance': xy,
            'block_position': a.tolist(), 'linear_speed': speed,
            'bowl_contacts': contact, 'gripper_contacts': gripping,
            'ee_distance': ee_distance, 'passed': bool(passed)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--condition', choices=['retry', 'feedback', 'memory_small', 'memory_large'], required=True)
    p.add_argument('--library', type=Path)
    p.add_argument('--split', choices=['pilot', 'learning', 'evaluation'], required=True)
    p.add_argument('--run-name', required=True)
    p.add_argument('--scenario', choices=['natural', 'first_tool_noop', 'place_displaced', 'first_two_noop'], default='natural')
    args = p.parse_args()
    root = args.root.resolve()
    source = Path(__file__).resolve().parent
    protocol = json.loads((source / 'protocol.json').read_text())
    allowed = protocol['seeds'][args.split]
    if args.seed not in allowed:
        raise ValueError('Seed is outside the declared split.')
    task = next(t for t in protocol['task_families'] if t['id'] == args.task)
    library = SkillLibrary(args.library) if args.library else None
    if args.condition.startswith('memory_') != (library is not None):
        raise ValueError('Memory conditions require an explicit frozen library')
    if args.split == 'learning' and args.condition != 'feedback':
        raise ValueError('Learning demonstrations must use feedback only')
    case = f'{args.task}_seed{args.seed}_{args.scenario}_{args.condition}'
    out = root / 'runs' / args.run_name / case
    if out.exists():
        raise RuntimeError('Refusing to overwrite an attempt.')
    out.mkdir(parents=True)
    fixture = root / 'fixtures' / args.split / f'{args.task}_seed{args.seed}'
    fixture.mkdir(parents=True, exist_ok=True)
    result = {
        'case': case, 'task': args.task, 'seed': args.seed, 'condition': args.condition,
        'split': args.split, 'instruction': task['instructions'][0],
        'objects': task['objects'], 'job_id': os.environ.get('SLURM_JOB_ID'),
        'source_hashes': {f.name: digest(f) for f in source.glob('*.py')},
        'reference_hashes': {n: digest(REFERENCE / n) for n in
                             ['official_environment.py', 'official_lmp.py', 'local_completion_adapter.py']},
        'scenario': args.scenario, 'condition_name': args.condition,
        'library_sha256': library.fingerprint if library else None,
        'harness_enabled_feedback': args.condition != 'retry',
        'protocol_sha256': digest(source / 'protocol.json'),
        'common_budgets': protocol['budgets'],
        'status': 'running', 'success': False, 'phase': 'environment_setup',
        'ground_truth_object_state': True, 'paid_api': False,
        'checker': {'xy_lt_m': .03, 'z_range_m': [.01, .10], 'linear_speed_lt_m_s': .01,
                    'requires_bowl_contact': True, 'requires_no_gripper_contact': True,
                    'ee_distance_gt_m': .08, 'settle_steps': 480,
                    'samples': 5, 'interval_steps': 24},
    }
    write(out / 'started.json', result)
    started = time.monotonic()
    env = adapter = harness = None
    actions = []

    def stop(_sig, _frame):
        raise TimeoutError('Episode exceeded its declared 600-second wall limit.')

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(600)
    try:
        os.chdir(REFERENCE / 'assets')
        np.random.seed(args.seed)
        env = official.PickPlaceEnv(render=True, high_res=True)
        official.env = env
        env.reset(task['objects'])
        initial_file = fixture / 'initial.json'
        if not initial_file.exists():
            initial = {'objects': {n: env.get_obj_pos(n).tolist() for n in task['objects']},
                       'bodies': state(), 'source_hash': digest(REFERENCE / 'official_environment.py')}
            pb.saveBullet(str(fixture / 'initial.bullet'))
            initial['bullet_sha256'] = digest(fixture / 'initial.bullet')
            write(initial_file, initial)
        initial = json.loads(initial_file.read_text())
        if digest(fixture / 'initial.bullet') != initial['bullet_sha256']:
            raise ValueError('Initial state fixture changed.')
        if initial['source_hash'] != digest(REFERENCE / 'official_environment.py'):
            raise ValueError('Fixture was made with different control/environment code.')
        # Both conditions restore the same file, including the first condition.
        pb.restoreState(fileName=str(fixture / 'initial.bullet'))
        now = state()
        actual, expected = numeric_state(now), numeric_state(initial['bodies'])
        if actual.shape != expected.shape:
            raise ValueError('Restored world has different bodies or joints.')
        delta = float(np.max(np.abs(actual - expected)))
        if delta > 1e-7:
            raise ValueError(f'Initial state differs from fixture: max absolute delta {delta}')
        obj_now = {n: env.get_obj_pos(n).tolist() for n in task['objects']}
        if obj_now != initial['objects']:
            raise ValueError('Model-visible initial object positions differ from fixture.')
        result['initial_state'] = {'fixture_sha256': initial['bullet_sha256'],
                                   'max_abs_delta': delta, 'exact_numeric_match': delta == 0,
                                   'model_visible_object_positions_equal': True,
                                   'objects': obj_now}
        write(out / 'initial_state.json', now)
        env.init_pos = {n: env.get_obj_pos(n) for n in task['objects']}
        env.sim_step = 0
        imageio.imwrite(out / 'before.png', env.get_camera_image())
        env.cache_video = [env.get_camera_image()]
        if args.task == 'nearest_bowl':
            block_pos = np.array(initial['objects']['blue block'])
            bowls = [n for n in task['objects'] if n.endswith('bowl')]
            distances = {n: float(np.linalg.norm(np.array(initial['objects'][n])[:2] - block_pos[:2]))
                         for n in bowls}
            target = min(distances, key=distances.get)
            targets = {'blue block': target}
            result['initial_bowl_distances'] = distances
        else:
            targets = task['target_rule']
        result['targets'] = targets

        def observe():
            return {
                'objects': {n: env.get_obj_pos(n).tolist() for n in task['objects']},
                'block_bowl_contacts': {
                    b: [n for n in task['objects'] if n.endswith('bowl') and
                        pb.getContactPoints(bodyA=env.obj_name_to_id[b], bodyB=env.obj_name_to_id[n])]
                    for b in task['objects'] if b.endswith('block')},
                'end_effector_position': env.get_ee_pos().tolist(),
                'placement_facts': {b: {n: check_target(env, b, n)['passed']
                    for n in task['objects'] if n.endswith('bowl')}
                    for b in task['objects'] if b.endswith('block')}}

        harness = RecoveryHarness(out, Limits(**protocol['budgets']['harness']),
                                  result['instruction'], {'objects': initial['objects']},
                                  task['objects'], official.BOUNDS[:2].tolist(),
                                  condition=args.condition, library=library,
                                  skill_satisfied=lambda block, bowl: check_target(env, block, bowl)['passed'])
        injected = 0

        class GuardedWrapper(official.LMP_wrapper):
            def put_first_on_second(self, first, second):
                def execute():
                    nonlocal injected
                    entry = {'first': first, 'second': second, 'start_step': env.sim_step}
                    actions.append(entry)
                    write(out / 'skill_calls.json', actions)
                    noop_limit = {'first_tool_noop': 1, 'first_two_noop': 2}.get(args.scenario, 0)
                    if injected < noop_limit:
                        injected += 1
                        entry['injected_noop'] = True
                        harness.emit('stress.fault_injected', fault=args.scenario, index=injected)
                        value = None
                    else:
                        before = observe()
                        block = ground(first, before, ' block')
                        value = super(GuardedWrapper, self).put_first_on_second(first, second)
                        if args.scenario == 'place_displaced' and not injected:
                            if not block:
                                raise RuntimeError('Cannot ground displaced-placement stress action')
                            current = env.get_obj_pos(block)
                            candidates = [current[:2] + np.array([dx, dy])
                                          for dx, dy in [(0.10, 0), (-0.10, 0), (0, .10), (0, -.10)]]
                            objects_now = observe()['objects']
                            candidates = [v for v in candidates
                                if all(lo + .03 < x < hi - .03 for x, (lo, hi) in zip(v, official.BOUNDS[:2]))
                                and all(np.linalg.norm(v - np.array(pos[:2])) > .065
                                        for name, pos in objects_now.items() if name != block)]
                            if not candidates:
                                raise RuntimeError('No clear in-bounds displacement site')
                            position = [*candidates[0].tolist(), .035]
                            body = env.obj_name_to_id[block]
                            orientation = pb.getBasePositionAndOrientation(body)[1]
                            pb.resetBasePositionAndOrientation(body, position, orientation)
                            pb.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0])
                            for _ in range(120):
                                env.step_sim_and_render()
                            injected += 1
                            entry['injected_displacement'] = position
                            harness.emit('stress.fault_injected', fault=args.scenario, block=block)

                    entry['end_step'] = env.sim_step
                    write(out / 'skill_calls.json', actions)
                    return value
                return harness.tool('put_first_on_second', [first, second], execute, observe)

        official_lmp.LMP_wrapper = GuardedWrapper
        adapter = LocalCompletionAdapter(Path(os.environ['CAP_SERVICE_FILE']),
                                         Path(os.environ['CAP_KEY_FILE']),
                                         out / 'model_calls', seed=args.seed,
                                         max_calls=protocol['budgets']['max_model_calls'])
        official_lmp.openai = types.SimpleNamespace(Completion=adapter)
        for config in official_lmp.cfg_tabletop['lmps'].values():
            config['engine'] = adapter.model

        def plan_and_execute(query):
            result['phase'] = 'language_program_execution'
            # A fresh LMP per round prevents stale helper variables. Operational
            # memory is supplied explicitly through the bounded recovery query.
            ui = official_lmp.setup_LMP(env, official_lmp.cfg_tabletop)
            ui(query, f'objects = {env.object_list}')

        def verify():
            result['phase'] = 'physical_verification'
            samples = []
            for i in range(480):
                env.step_sim_and_render()
                if i >= 360 and (i + 1) % 24 == 0:
                    samples.append({'step': env.sim_step,
                                    'targets': [check_target(env, block, bowl)
                                                for block, bowl in targets.items()]})
            return {'success': len(samples) == 5 and all(t['passed'] for s in samples for t in s['targets']),
                    'samples': samples}

        repair_wrapper = GuardedWrapper(env, {'env': {
            'init_objs': list(env.obj_name_to_id), 'coords': official_lmp.lmp_tabletop_coords}})
        outcome = harness.run_with_experience(plan_and_execute, observe, verify,
                              lambda exc: isinstance(exc, (ToolContractError, ValueError, KeyError,
                                                            NameError, SyntaxError, IndexError, TypeError,
                                                            AssertionError)),
                              repair_wrapper.put_first_on_second)
        result['harness_outcome'] = outcome
        result['harness_rounds'] = harness.rounds
        result['terminal_samples'] = harness.rounds[-1]['verdict']['samples']
        result['success'] = outcome['success']
        result['status'] = 'completed'
        result['failure_kind'] = None if result['success'] else outcome['stop_reason']
        result['fault_injected'] = injected
        result['final_positions'] = {n: env.get_obj_pos(n).tolist() for n in task['objects']}
        result['non_target_displacement_m'] = {
            n: float(np.linalg.norm(env.get_obj_pos(n) - np.array(initial['objects'][n])))
            for n in task['objects'] if n.endswith('block') and n not in targets}
    except Exception as exc:
        result['status'] = 'error'
        result['failure_kind'] = type(exc).__name__
        result['error'] = traceback.format_exc()
    finally:
        signal.alarm(0)
        if adapter is not None:
            result['model_usage'] = adapter.summary()
        result['skill_calls'] = actions
        if harness is not None:
            result['observed_actions'] = harness.observed_actions
            result['recovery_transitions'] = harness.transitions
            result['action_ledger'] = harness.action_ledger
            result['physically_rechecked_skips'] = harness.skipped_calls
            result['experience_fallbacks'] = harness.experience_fallbacks
            result['round_modes'] = harness.round_modes
            result['harness_rounds'] = harness.rounds
        if library and digest(args.library) != library.fingerprint:
            result['status'] = 'error'
            result['failure_kind'] = 'FrozenLibraryMutated'
        if env is not None:
            result['sim_steps'] = env.sim_step
            try:
                imageio.imwrite(out / 'after.png', env.get_camera_image())
                if env.cache_video:
                    imageio.mimwrite(out / 'rollout.mp4', env.cache_video, fps=8,
                                    codec='libx264', macro_block_size=1)
                    result['video_frames'] = len(env.cache_video)
                    result['video_fps'] = 8
            except Exception:
                result['media_error'] = traceback.format_exc()
        if pb.isConnected():
            pb.disconnect()
        result['wall_seconds'] = time.monotonic() - started
        result['artifact_hashes'] = {str(f.relative_to(out)): digest(f)
                                    for f in out.rglob('*') if f.is_file() and f.name != 'result.json'}
        write(out / 'result.json', result)
    print(json.dumps({k: result.get(k) for k in ['case', 'status', 'success', 'failure_kind', 'wall_seconds']}), flush=True)
    # Task failures are valid evaluation outcomes; infrastructure errors are nonzero.
    return 0 if result['status'] == 'completed' and not result.get('media_error') else 2


if __name__ == '__main__':
    sys.exit(main())
