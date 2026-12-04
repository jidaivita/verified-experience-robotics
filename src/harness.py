"""Small execution harness: tool contracts, bounded recovery, context and traces.

The planner and robot controller are supplied by the caller. This layer never
invents a corrective robot action or changes the evaluator's outcome.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time


class ToolContractError(ValueError):
    pass


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Limits:
    max_rounds: int = 3
    max_tool_calls: int = 6
    max_seconds: float = 600


class ExecutionHarness:
    def __init__(self, output, limits, instruction, initial_scene, objects, bounds):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.limits = limits
        self.instruction = instruction
        self.initial_scene = initial_scene
        self.objects = set(objects)
        self.bounds = bounds
        self.started = time.monotonic()
        self.tool_calls = 0
        self.rounds = []
        self.events = 0
        self.emit('session.started', limits=vars(limits), instruction=instruction)

    def emit(self, kind, **data):
        row = {'sequence': self.events, 'kind': kind,
               'elapsed_seconds': time.monotonic() - self.started, 'data': data}
        with (self.output / 'harness_trace.jsonl').open('a') as f:
            f.write(json.dumps(row, default=lambda x: x.tolist()) + '\n')
        self.events += 1

    def check_time(self):
        if time.monotonic() - self.started >= self.limits.max_seconds:
            raise BudgetExceeded('Episode wall-time budget exhausted.')

    def validate_position(self, value):
        try:
            values = [float(x) for x in value]
        except (TypeError, ValueError):
            raise ToolContractError('Position must contain two finite XY coordinates.')
        if len(values) != 2 or not all(math.isfinite(x) for x in values):
            raise ToolContractError('Position must contain two finite XY coordinates.')
        if any(not lo <= x <= hi for x, (lo, hi) in zip(values, self.bounds)):
            raise ToolContractError('Position is outside the declared tabletop workspace.')
        return values

    def validate_object_or_position(self, value):
        if isinstance(value, str):
            if value not in self.objects:
                raise ToolContractError('Unknown object name: ' + value)
            return value
        return self.validate_position(value)

    def tool(self, name, arguments, execute, observe):
        self.check_time()
        self.emit('tool.request', name=name, arguments=arguments)
        if self.tool_calls >= self.limits.max_tool_calls:
            self.emit('tool.rejected', name=name, reason='tool_budget_exhausted')
            raise BudgetExceeded('Robot-tool budget exhausted.')
        try:
            if name == 'put_first_on_second':
                scene = observe()
                for value in arguments:
                    self.validate_object_or_position(value)
                    if isinstance(value, str):
                        self.validate_position(scene['objects'][value][:2])
            elif name in ['goto_pos', 'pick_place']:
                for value in arguments:
                    self.validate_position(value)
            else:
                raise ToolContractError('Robot tool is not registered: ' + name)
        except ToolContractError as exc:
            self.emit('tool.rejected', name=name, reason=str(exc))
            raise
        self.tool_calls += 1
        start = time.monotonic()
        try:
            value = execute()
        except Exception as exc:
            self.emit('tool.error', name=name, error_type=type(exc).__name__, message=str(exc))
            raise
        self.emit('tool.result', name=name, elapsed_seconds=time.monotonic() - start,
                  observation=observe())
        return value

    def recovery_query(self, last):
        # This is operational feedback, not the grader's hidden target mapping.
        feedback = {'initial_scene': self.initial_scene,
                    'current_scene': last['observation'],
                    'goal_satisfied': last['success'],
                    'execution_error': last['error'],
                    'completed_rounds': len(self.rounds),
                    'remaining_robot_tool_calls': self.limits.max_tool_calls - self.tool_calls}
        self.emit('context.packed', feedback=feedback)
        return (
            'Continue the original task from the current scene. Original instruction: '
            + self.instruction
            + ' The previous execution did not satisfy the physical goal. Inspect the feedback, '
              'then generate code to finish the task. Re-observe positions with the provided APIs. '
              'Do not redo parts already satisfied. If the task asks for the closest bowl, the '
              'intended bowl is the one closest in initial_scene, even if a block has moved. '
              'Use only the existing robot APIs. Feedback: '
            + json.dumps(feedback, sort_keys=True)
        )

    def run(self, plan_and_execute, observe, verify, recoverable):
        outcome = {'success': False, 'stop_reason': 'round_budget_exhausted'}
        for index in range(self.limits.max_rounds):
            self.check_time()
            before = observe()
            self.emit('observation', round=index, scene=before)
            query = self.instruction if index == 0 else self.recovery_query(self.rounds[-1])
            self.emit('planner.started', round=index, query=query)
            error = None
            terminal_error = False
            try:
                plan_and_execute(query)
            except BudgetExceeded as exc:
                error = {'type': type(exc).__name__, 'message': str(exc)}
                terminal_error = True
            except Exception as exc:
                error = {'type': type(exc).__name__, 'message': str(exc)}
                terminal_error = not recoverable(exc)
            verdict = verify()
            after = observe()
            row = {'index': index, 'success': bool(verdict['success']), 'error': error,
                   'observation': after, 'verdict': verdict}
            self.rounds.append(row)
            self.emit('verifier.result', round=index, **row)
            state = {'instruction': self.instruction, 'rounds': self.rounds,
                     'tool_calls': self.tool_calls, 'limits': vars(self.limits)}
            temporary = self.output / 'session_state.json.tmp'
            temporary.write_text(json.dumps(state, indent=2))
            temporary.replace(self.output / 'session_state.json')
            if row['success']:
                outcome = {'success': True, 'stop_reason': 'goal_satisfied'}
                break
            if terminal_error:
                outcome['stop_reason'] = 'terminal_error'
                break
            if self.tool_calls >= self.limits.max_tool_calls:
                outcome['stop_reason'] = 'tool_budget_exhausted'
                break
        outcome.update(rounds=len(self.rounds), robot_tool_calls=self.tool_calls)
        self.emit('session.stopped', **outcome)
        return outcome
