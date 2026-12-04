"""Compile verified recovery demonstrations into a small, read-only skill library.

This is case-based skill acquisition, not weight training or a full ASPIRE replica.
The only supported program retries unmet, agent-issued placement intents using
fresh object bindings. No task grader targets or fault-injector labels are read.
"""
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ground(argument, observation, suffix):
    objects = observation.get('objects', {})
    if isinstance(argument, str):
        return argument if argument in objects and argument.endswith(suffix) else None
    try:
        point = [float(x) for x in argument]
        if len(point) != 2 or not all(math.isfinite(x) for x in point):
            return None
        candidates = sorted((math.dist(point, pos[:2]), name)
                            for name, pos in objects.items() if name.endswith(suffix))
        # Refuse uncertain coordinate bindings instead of guessing a target.
        if candidates and candidates[0][0] < .025:
            if len(candidates) == 1 or candidates[1][0] - candidates[0][0] > .02:
                return candidates[0][1]
    except (TypeError, ValueError):
        pass
    return None


def pair_satisfied(observation, pair):
    return observation.get('placement_facts', {}).get(pair[0], {}).get(pair[1], False) is True


def recovery_state(actions, observation):
    """Use only issued commands and public scene evidence, never hidden goals."""
    intents = {}
    conflicts = set()
    unsupported = False
    for action in actions:
        pair = action.get('intent')
        if not pair:
            unsupported = True
            continue
        previous = intents.get(pair[0])
        if previous and previous['intent'][1] != pair[1]:
            conflicts.add(pair[0])
        intents[pair[0]] = action
    pending, completed = [], []
    for block, action in intents.items():
        pair = action['intent']
        if pair_satisfied(observation, pair):
            completed.append(pair)
        else:
            start = action['before']['objects'][block]
            current = observation['objects'][block]
            pending.append({'intent': pair, 'motion': 'stationary' if
                            math.dist(start[:2], current[:2]) < .015 else 'displaced'})
    for item in pending:
        item['signature'] = item['motion'] + '|partial=' + str(int(bool(completed)))
    return {'pending': pending, 'completed': completed,
            'supported': bool(intents) and not unsupported and not conflicts,
            'conflicting_blocks': sorted(conflicts)}


class SkillLibrary:
    def __init__(self, path):
        self.path = Path(path)
        self.fingerprint = sha(path)
        self.data = json.loads(self.path.read_text())
        if self.data.get('schema') != 'verified-retry-v1':
            raise ValueError('Unsupported skill schema')
        self.entries = {row['signature']: row for row in self.data['skills']}
        if any(row['program'] != 'retry_unmet_placement_intents' or not row['evidence']
               for row in self.entries.values()):
            raise ValueError('Unverified or unsupported skill')

    def propose(self, state):
        if not state['supported'] or not state['pending']:
            return None
        proposal = []
        for pending in state['pending']:
            skill = self.entries.get(pending['signature'])
            if skill is None:
                return None
            proposal.append({'intent': pending['intent'], 'skill_id': skill['id'],
                             'evidence': skill['evidence']})
        return proposal


def build_library(case_paths, output, allowed_seeds):
    """Admission requires a successful later round with exactly the needed repairs."""
    grouped, sources = {}, []
    seen = set()
    for path in case_paths:
        path = Path(path)
        result = json.loads(path.read_text())
        if result['split'] != 'learning' or result['condition'] != 'feedback':
            raise ValueError('Only feedback demonstrations from learning split are allowed')
        if result['seed'] not in allowed_seeds or result['case'] in seen:
            raise ValueError('Disallowed seed or duplicate demonstration')
        seen.add(result['case'])
        sources.append({'case': result['case'], 'sha256': sha(path),
                        'status': result['status'], 'success': result['success']})
        if result['status'] != 'completed' or not result['success'] or result.get('media_error'):
            continue
        for transition in result.get('recovery_transitions', []):
            index = transition['round']
            state = transition['state']
            rounds = result['harness_rounds']
            if not state['supported'] or not state['pending'] or not rounds[index]['success']:
                continue
            if rounds[index].get('error') or any(r['success'] for r in rounds[:index]):
                continue
            expected = {tuple(row['intent']) for row in state['pending']}
            calls = [row for row in result['observed_actions'] if row['round'] == index]
            actual = [tuple(row['intent']) for row in calls if row.get('intent')]
            # The compiler extracts a demonstrated retry, never invents one from success alone.
            if len(actual) != len(calls) or len(actual) != len(expected) or set(actual) != expected:
                continue
            if not all(pair_satisfied(rounds[index]['observation'], pair) for pair in expected):
                continue
            evidence = result['case'] + ':round' + str(index)
            for pending in state['pending']:
                grouped.setdefault(pending['signature'], set()).add(evidence)
    skills = [{'id': 'retry-' + hashlib.sha256(signature.encode()).hexdigest()[:10],
               'signature': signature, 'program': 'retry_unmet_placement_intents',
               'evidence': sorted(evidence)} for signature, evidence in sorted(grouped.items())]
    library = {'schema': 'verified-retry-v1', 'compiler_sha256': sha(__file__),
               'demonstration_count': len(sources), 'sources': sources, 'skills': skills,
               'scene_coordinates_stored': False, 'task_grader_targets_used': False,
               'parameters_trained': False, 'test_time_mutation': False}
    output = Path(output)
    with output.open('x') as handle:
        json.dump(library, handle, indent=2)
    return library
