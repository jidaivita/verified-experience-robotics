import copy
import json
from pathlib import Path
import tempfile
import unittest

from experience import SkillLibrary
from harness import Limits
from recovery_harness import RecoveryHarness


class IntegratedRecoveryTests(unittest.TestCase):
    def make(self, directory, max_tools=4):
        root = Path(directory)
        path = root/'library.json'
        path.write_text(json.dumps({'schema': 'verified-retry-v1', 'skills': [{
            'id': 'unit-verified', 'signature': 'stationary|partial=0',
            'program': 'retry_unmet_placement_intents', 'evidence': ['learning-case:round1']}]}))
        world = {'objects': {'blue block': [0, -.4, .02], 'blue bowl': [.1, -.6, .02]},
                 'placement_facts': {'blue block': {'blue bowl': False}}}
        h = RecoveryHarness(root/'case', Limits(max_rounds=3, max_tool_calls=max_tools),
            'Put blue block in blue bowl.', {'objects': copy.deepcopy(world['objects'])},
            list(world['objects']), [[-.3, .3], [-.8, -.2]], condition='memory_large',
            library=SkillLibrary(path),
            skill_satisfied=lambda a, b: world['placement_facts'][a][b])
        return h, world

    def test_unsuccessful_cached_attempt_returns_to_executable_planning(self):
        with tempfile.TemporaryDirectory() as directory:
            h, world = self.make(directory)
            queries, moves = [], []
            def move(a, b):
                def execute():
                    moves.append((a, b))
                    if len(moves) == 3:
                        world['placement_facts'][a][b] = True
                return h.tool('put_first_on_second', [a, b], execute,
                              lambda: copy.deepcopy(world))
            def planner(query):
                queries.append(query)
                move('blue block', 'blue bowl')
            outcome = h.run_with_experience(planner, lambda: copy.deepcopy(world),
                lambda: {'success': world['placement_facts']['blue block']['blue bowl']},
                lambda exc: True, move)
            self.assertTrue(outcome['success'])
            self.assertEqual(h.round_modes, ['model', 'verified_experience', 'model'])
            self.assertEqual(h.experience_fallbacks, 1)
            self.assertEqual(len(queries), 2)
            self.assertIn('executable Python', queries[-1])
            self.assertEqual(outcome['robot_tool_calls'], 3)
            self.assertEqual(h.transitions[-1]['selection_reason'], 'previous_experience_still_unmet')

    def test_failed_experience_cannot_expand_the_shared_tool_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            h, world = self.make(directory, max_tools=2)
            def move(a, b):
                return h.tool('put_first_on_second', [a, b], lambda: None,
                              lambda: copy.deepcopy(world))
            outcome = h.run_with_experience(lambda query: move('blue block', 'blue bowl'),
                lambda: copy.deepcopy(world), lambda: {'success': False}, lambda exc: True, move)
            self.assertFalse(outcome['success'])
            self.assertEqual(outcome['stop_reason'], 'tool_budget_exhausted')
            self.assertEqual(outcome['robot_tool_calls'], 2)
            self.assertEqual(h.round_modes, ['model', 'verified_experience'])

    def test_skipped_dispatch_is_explicit_and_disturbance_invalidates_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            h, world = self.make(directory)
            def move():
                return h.tool('put_first_on_second', ['blue block', 'blue bowl'],
                    lambda: world['placement_facts']['blue block'].update({'blue bowl': True}),
                    lambda: copy.deepcopy(world))
            move()
            move()
            world['placement_facts']['blue block']['blue bowl'] = False
            move()
            self.assertEqual([a['physical_dispatch'] for a in h.observed_actions], [True, False, True])
            self.assertEqual(h.tool_calls, 2)
            self.assertEqual(h.skipped_calls, 1)

    def test_verbal_acknowledgement_never_populates_experience_or_counts_as_action(self):
        with tempfile.TemporaryDirectory() as directory:
            h, world = self.make(directory)
            queries = []
            outcome = h.run_with_experience(queries.append, lambda: copy.deepcopy(world),
                lambda: {'success': False}, lambda exc: True, lambda *args: self.fail('No intent was issued'))
            self.assertFalse(outcome['success'])
            self.assertEqual(h.tool_calls, 0)
            self.assertEqual(h.round_modes, ['model', 'model', 'model'])
            self.assertEqual(h.observed_actions, [])
            self.assertIn('executed no robot action', queries[1])


if __name__ == '__main__':
    unittest.main()
