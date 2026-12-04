"""Incremental recovery policies on top of the frozen CaP execution harness."""
import json
from harness import ExecutionHarness, Limits, ToolContractError, BudgetExceeded


class NoRobotAction(ValueError):
    pass


class BlindRetryHarness(ExecutionHarness):
    def recovery_query(self,last):
        feedback={'initial_scene':self.initial_scene,'goal_satisfied':False,
                  'completed_rounds':len(self.rounds),
                  'remaining_robot_tool_calls':self.limits.max_tool_calls-self.tool_calls}
        self.emit('context.packed',feedback=feedback)
        return ('Try the original task again from the existing scene. Original instruction: '
                +self.instruction+' Generate Python code using the existing APIs. '
                'The goal has not been satisfied. Re-observe positions using the APIs. '
                'For closest-bowl instructions, use the bowl closest in initial_scene. '
                'Do not reset the scene. Context: '+json.dumps(feedback,sort_keys=True))


class OptimizedHarness(ExecutionHarness):
    def __init__(self,*args,skill_satisfied,**kwargs):
        super().__init__(*args,**kwargs)
        self.skill_satisfied=skill_satisfied
        self.action_ledger=[]
        self.confirmed_pairs=set()
        self.skipped_calls=0

    def tool(self,name,arguments,execute,observe):
        self.check_time()
        pair=tuple(arguments) if name=='put_first_on_second' and len(arguments)==2 and all(isinstance(x,str) for x in arguments) else None
        if pair in self.confirmed_pairs and self.skill_satisfied(*pair):
            # Recheck the actual world; past success alone cannot suppress an action.
            self.skipped_calls+=1
            record={'name':name,'arguments':arguments,'status':'already_satisfied_rechecked',
                    'round':len(self.rounds),'physical_dispatch':False}
            self.action_ledger.append(record)
            self.emit('tool.skipped',**record)
            return None
        before=self.tool_calls
        try:
            value=super().tool(name,arguments,execute,observe)
        except Exception as exc:
            self.action_ledger.append({'name':name,'arguments':arguments,'status':'error',
                                      'error_type':type(exc).__name__,'message':str(exc),
                                      'round':len(self.rounds),'physical_dispatch':self.tool_calls>before})
            raise
        satisfied=bool(pair and self.skill_satisfied(*pair))
        if satisfied:self.confirmed_pairs.add(pair)
        record={'name':name,'arguments':arguments,'status':'postcondition_satisfied' if satisfied else 'postcondition_not_satisfied',
                'round':len(self.rounds),'physical_dispatch':True}
        self.action_ledger.append(record)
        self.emit('skill.postcondition',**record)
        return value

    def recovery_query(self,last):
        feedback={'initial_scene':self.initial_scene,'current_scene':last['observation'],
                  'goal_satisfied':last['success'],'execution_error':last['error'],
                  'recent_actions':self.action_ledger[-8:],
                  'completed_rounds':len(self.rounds),
                  'remaining_robot_tool_calls':self.limits.max_tool_calls-self.tool_calls}
        self.emit('context.packed',feedback=feedback)
        return ('Complete the remaining physical work. Original instruction: '+self.instruction
                +' Return executable Python statements invoking the existing robot APIs; '
                'an explanation, comment, string, pass statement or empty program cannot finish the task. '
                'The physical checker still reports failure. Inspect the current objects and contacts. '
                'Re-observe positions through the APIs. Use recent_actions to avoid repeating a '
                'placement that is still satisfied; retry any placement that had no effect. '
                'For closest-bowl requests, the intended bowl is fixed by initial_scene. '
                'Do not reset the world or invent tools. Feedback: '+json.dumps(feedback,sort_keys=True))

    def run(self,plan_and_execute,observe,verify,recoverable):
        def action_checked_plan(query):
            before=(self.tool_calls,self.skipped_calls)
            plan_and_execute(query)
            if before==(self.tool_calls,self.skipped_calls):
                self.emit('planner.no_robot_action',round=len(self.rounds))
                raise NoRobotAction('The program executed no robot action. Return code that calls an existing robot skill; verbal confirmation is not an action.')
        def settled_verify():
            verdict=verify()
            # Verification advances/settles physics. Recheck requested skills after
            # that settling, without reading the grader's target assignment.
            for action in self.action_ledger:
                pair=action['arguments']
                if action['name']=='put_first_on_second' and len(pair)==2 and all(isinstance(x,str) for x in pair):
                    if self.skill_satisfied(*pair):self.confirmed_pairs.add(tuple(pair))
            return verdict
        return super().run(action_checked_plan,observe,settled_verify,
                           lambda exc:isinstance(exc,NoRobotAction) or recoverable(exc))
