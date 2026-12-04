"""Failure-driven checks: no action, partial work, stale completion and budgets."""
import json
from pathlib import Path
import tempfile
import unittest
from harness_optimized import OptimizedHarness,BlindRetryHarness,Limits,BudgetExceeded


class RecoveryBehavior(unittest.TestCase):
    def make(self,directory,world,cls=OptimizedHarness,**limits):
        args=[directory,Limits(**limits),'Sort blocks into matching bowls.',
              {'objects':{'blue block':[0,-.4,0],'blue bowl':[0,-.5,0]}},
              ['blue block','red block','blue bowl','red bowl'],[[-.3,.3],[-.8,-.2]]]
        return cls(*args,**({'skill_satisfied':lambda a,b:world.get((a,b),False)}if cls==OptimizedHarness else {}))

    def observe(self):
        return {'objects':{x:[0,-.5,0]for x in ['blue block','red block','blue bowl','red bowl']}}

    def test_no_action_gets_explicit_repair_and_cannot_self_certify(self):
        with tempfile.TemporaryDirectory() as d:
            world={};h=self.make(d,world);queries=[]
            def planner(q):
                queries.append(q)
                if len(queries)==2:
                    self.assertIn('executed no robot action',q)
                    self.assertIn('executable Python',q)
                    h.tool('put_first_on_second',['blue block','blue bowl'],lambda:world.update(done=True),self.observe)
            result=h.run(planner,self.observe,lambda:{'success':world.get('done',False)},lambda e:True)
            self.assertTrue(result['success']);self.assertEqual(result['rounds'],2)

    def test_completed_skill_is_skipped_but_disturbed_skill_runs_again(self):
        with tempfile.TemporaryDirectory() as d:
            world={};h=self.make(d,world);actions=[];pair=('blue block','blue bowl')
            def execute():actions.append(pair);world[pair]=True
            h.tool('put_first_on_second',list(pair),execute,self.observe)
            h.tool('put_first_on_second',list(pair),execute,self.observe)
            self.assertEqual(len(actions),1);self.assertEqual(h.skipped_calls,1)
            world[pair]=False
            h.tool('put_first_on_second',list(pair),execute,self.observe)
            self.assertEqual(len(actions),2);self.assertEqual(h.tool_calls,2)

    def test_partial_work_only_dispatches_unsatisfied_part(self):
        with tempfile.TemporaryDirectory() as d:
            world={};h=self.make(d,world);actions=[];rounds=[]
            pairs=[('blue block','blue bowl'),('red block','red bowl')]
            def planner(q):
                rounds.append(q)
                for pair in pairs:
                    def execute(pair=pair):
                        actions.append(pair)
                        if pair==pairs[0] or len(rounds)>1:world[pair]=True
                    h.tool('put_first_on_second',list(pair),execute,self.observe)
            result=h.run(planner,self.observe,lambda:{'success':all(world.get(p,False)for p in pairs)},lambda e:True)
            self.assertTrue(result['success']);self.assertEqual(actions.count(pairs[0]),1)
            self.assertEqual(actions.count(pairs[1]),2)

    def test_blind_retry_receives_no_error_or_current_state(self):
        with tempfile.TemporaryDirectory() as d:
            h=self.make(d,{},cls=BlindRetryHarness)
            h.rounds=[{'success':False}]
            q=h.recovery_query({'success':False,'observation':{'secret_state':1},'error':{'secret_error':2}})
            self.assertNotIn('secret_state',q);self.assertNotIn('secret_error',q)
            self.assertIn('initial_scene',q)

    def test_skips_do_not_allow_extra_physical_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            world={};h=self.make(d,world,max_tool_calls=1);pair=('blue block','blue bowl')
            h.tool('put_first_on_second',list(pair),lambda:world.update({pair:True}),self.observe)
            h.tool('put_first_on_second',list(pair),lambda:None,self.observe)
            with self.assertRaises(BudgetExceeded):
                h.tool('put_first_on_second',['red block','red bowl'],lambda:None,self.observe)
            self.assertEqual(h.tool_calls,1)


if __name__=='__main__':unittest.main()
