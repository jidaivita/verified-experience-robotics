"""One recovery loop: verified experience, then explicit-action model fallback."""
from harness_optimized import OptimizedHarness
from experience import ground, recovery_state


class RecoveryHarness(OptimizedHarness):
    def __init__(self, *args, condition, library=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.condition = condition
        self.library = library
        self.observed_actions = []
        self.transitions = []
        self.active_round = 0
        self.round_modes = []
        self.experience_attempted_intents = set()
        self.experience_fallbacks = 0

    def tool(self, name, arguments, execute, observe):
        before = observe()
        first = ground(arguments[0], before, ' block') if len(arguments) == 2 else None
        second = ground(arguments[1], before, ' bowl') if len(arguments) == 2 else None
        row = {'round': self.active_round, 'name': name, 'before': before,
               'intent': [first, second] if first and second else None}
        self.emit('tool.before', **row)
        count_before = self.tool_calls
        try:
            return super().tool(name, arguments, execute, observe)
        finally:
            row['after'] = observe()
            row['physical_dispatch'] = self.tool_calls > count_before
            self.observed_actions.append(row)
            self.emit('tool.effect', **row)

    def recovery_query(self, last):
        if self.condition == 'retry':
            self.emit('context.retry', instruction=self.instruction)
            return self.instruction
        return super().recovery_query(last)

    def run_with_experience(self, planner, observe, verify, recoverable, execute_intent):
        def guided(query):
            self.active_round = len(self.rounds)
            proposal = None
            if self.active_round:
                state = recovery_state(self.observed_actions, observe())
                if self.library:
                    proposal = self.library.propose(state)
                matched = proposal
                reason = 'verified_match' if proposal else 'no_verified_match'
                if proposal and any(tuple(step['intent']) in self.experience_attempted_intents
                                    for step in proposal):
                    # An entry's past success is not proof that it worked now.
                    # Preserve the same remaining round/tool budgets for re-planning.
                    proposal = None
                    reason = 'previous_experience_still_unmet'
                    self.experience_fallbacks += 1
                transition = {'round': self.active_round, 'state': state, 'proposal': proposal,
                              'matched_proposal': matched, 'selection_reason': reason}
                self.transitions.append(transition)
                self.emit('recovery.selection', **transition)
            if proposal:
                self.round_modes.append('verified_experience')
                for step in proposal:
                    self.experience_attempted_intents.add(tuple(step['intent']))
                    # Resolve named objects again in the existing controller.
                    execute_intent(*step['intent'])
            else:
                self.round_modes.append('model')
                planner(query)
        outcome = super().run(guided, observe, verify, recoverable)
        return outcome
