import copy
import json
from pathlib import Path
import tempfile
import unittest

from experience import SkillLibrary, build_library, ground, recovery_state
from harness import Limits
from recovery_harness import RecoveryHarness


def scene(blue_done=False, red_done=True, blue_x=0):
    return {'objects': {'blue block': [blue_x, -.4, .02], 'red block': [.2, -.4, .02],
                        'blue bowl': [.1, -.6, .02], 'red bowl': [-.1, -.6, .02]},
            'placement_facts': {'blue block': {'blue bowl': blue_done},
                                'red block': {'red bowl': red_done}}}


def actions():
    return [{'intent': [c + ' block', c + ' bowl'], 'before': scene(), 'round': 0}
            for c in ['blue', 'red']]


def demonstration():
    state = recovery_state(actions(), scene())
    return {'split': 'learning', 'seed': 1000, 'condition': 'feedback', 'case': 'train1',
            'status': 'completed', 'success': True,
            'recovery_transitions': [{'round': 1, 'state': state}],
            'harness_rounds': [{'success': False}, {'success': True, 'observation': scene(True)}],
            'observed_actions': actions() + [
                {'intent': ['blue block', 'blue bowl'], 'round': 1}]}


class ExperienceTests(unittest.TestCase):
    def test_partial_state_uses_physical_evidence_and_skips_completed(self):
        state = recovery_state(actions(), scene())
        self.assertEqual([x['intent'] for x in state['pending']], [['blue block', 'blue bowl']])
        self.assertEqual(state['completed'], [['red block', 'red bowl']])
        self.assertEqual(state['pending'][0]['signature'], 'stationary|partial=1')

    def test_ambiguous_coordinates_and_conflicting_intents_decline_repair(self):
        observed = scene()
        observed['objects']['green bowl'] = [.105, -.6, .02]
        self.assertIsNone(ground([.1, -.6], observed, ' bowl'))
        conflicting = actions() + [{'intent': ['blue block', 'red bowl'], 'before': scene()}]
        self.assertFalse(recovery_state(conflicting, scene())['supported'])

    def test_verified_demonstration_compiles_without_scene_bindings(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p/'case.json').write_text(json.dumps(demonstration()))
            data = build_library([p/'case.json'], p/'library.json', [1000])
            serialized = json.dumps(data['skills'])
            self.assertNotIn('blue block', serialized)
            self.assertNotIn('objects', serialized)
            proposal = SkillLibrary(p/'library.json').propose(recovery_state(actions(), scene()))
            self.assertEqual(proposal[0]['intent'], ['blue block', 'blue bowl'])

    def test_failed_unverified_and_nonmatching_repairs_never_enter_library(self):
        for mutation in ['failure', 'unverified', 'wrong_action', 'duplicate_action']:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                case = demonstration()
                if mutation == 'failure': case['success'] = False
                if mutation == 'unverified': case['harness_rounds'][1]['observation'] = scene(False)
                if mutation == 'wrong_action': case['observed_actions'][-1]['intent'][1] = 'red bowl'
                if mutation == 'duplicate_action': case['observed_actions'].append(copy.deepcopy(case['observed_actions'][-1]))
                p = Path(directory)
                (p/'case.json').write_text(json.dumps(case))
                data = build_library([p/'case.json'], p/'library.json', [1000])
                self.assertEqual(data['skills'], [])

    def test_held_out_and_memory_generated_cases_are_rejected(self):
        for field, value in [('split', 'evaluation'), ('seed', 8000), ('condition', 'memory_large')]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                p = Path(directory)
                case = demonstration()
                case[field] = value
                (p/'case.json').write_text(json.dumps(case))
                with self.assertRaises(ValueError):
                    build_library([p/'case.json'], p/'library.json', [1000])

    def test_experience_executes_under_same_budget_and_avoids_second_model_call(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p/'case.json').write_text(json.dumps(demonstration()))
            build_library([p/'case.json'], p/'library.json', [1000])
            world = scene()
            model_queries, physical_calls = [], []
            harness = RecoveryHarness(p/'episode', Limits(max_rounds=3, max_tool_calls=3),
                                      'Sort both blocks.', {'objects': world['objects']},
                                      list(world['objects']), [[-.3, .3], [-.8, -.2]],
                                      condition='memory_large', library=SkillLibrary(p/'library.json'),
                                      skill_satisfied=lambda a, b: world['placement_facts'][a].get(b, False))
            def move(first, second):
                def execute():
                    physical_calls.append([first, second])
                    if harness.active_round:
                        world['placement_facts'][first][second] = True
                return harness.tool('put_first_on_second', [first, second], execute,
                                    lambda: copy.deepcopy(world))
            def planner(query):
                model_queries.append(query)
                move('blue block', 'blue bowl')
                move('red block', 'red bowl')
            outcome = harness.run_with_experience(planner, lambda: copy.deepcopy(world),
                lambda: {'success': world['placement_facts']['blue block']['blue bowl']},
                lambda exc: True, move)
            self.assertTrue(outcome['success'])
            self.assertEqual(len(model_queries), 1)
            self.assertEqual(physical_calls, [['blue block', 'blue bowl'],
                                            ['red block', 'red bowl'], ['blue block', 'blue bowl']])
            self.assertEqual(outcome['robot_tool_calls'], 3)

    def test_unseen_signature_falls_back_to_planner(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p/'case.json').write_text(json.dumps(demonstration()))
            build_library([p/'case.json'], p/'library.json', [1000])
            state = recovery_state(actions(), scene(blue_x=.08))
            self.assertIsNone(SkillLibrary(p/'library.json').propose(state))


if __name__ == '__main__':
    unittest.main()
