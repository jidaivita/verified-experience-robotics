"""One held-out slice for an unchanged policy and frozen memory library."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from experience import sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
 root=a.root.resolve();source=Path(__file__).resolve().parent;dest=root/'pipeline_status.json';assert not dest.exists()
 state={'state':'running','job_id':os.environ.get('SLURM_JOB_ID'),'started_unix':time.time()}
 def save():
  tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(dest)
 save()
 try:
  freeze=json.loads((root/'freeze.json').read_text())
  for n,v in freeze['source_hashes'].items():assert sha(source/n)==v,n
  for n,v in freeze['library_hashes'].items():assert sha(root/'libraries'/n)==v,n
  subprocess.run([sys.executable,'-m','unittest','test_experience','test_optimization','test_integrated','-v'],cwd=source,check=True)
  state['active_stage']='formal_holdout';save()
  subprocess.run([sys.executable,str(source/'run_study.py'),'--root',str(root),'--stage','evaluation','--run-name','formal-confirmation-v1','--workers','4'],check=True)
  subprocess.run([sys.executable,str(source/'analyze_study.py'),str(root/'runs/formal-confirmation-v1'),'--verify-videos'],check=True)
  report=json.loads((root/'runs/formal-confirmation-v1/analysis.json').read_text());assert report['complete'] and report['episodes']==480 and not report['audit_errors']
  for n,v in freeze['source_hashes'].items():assert sha(source/n)==v,n
  for n,v in freeze['library_hashes'].items():assert sha(root/'libraries'/n)==v,n
  state.update(state='complete',finished_unix=time.time(),episodes=480,source_and_libraries_unchanged=True);save()
 except Exception as exc:
  state.update(state='failed',finished_unix=time.time(),error=repr(exc));save();raise

if __name__=='__main__':main()
