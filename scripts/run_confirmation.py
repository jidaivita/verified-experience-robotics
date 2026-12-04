"""Run all 480 frozen evaluation cases into a fresh output directory."""
import argparse,os,shutil,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
p.add_argument('--service',type=Path,required=True);p.add_argument('--key-file',type=Path,required=True)
p.add_argument('--workers',type=int,choices=[1,2,4],default=4);a=p.parse_args()
r=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
assert (r/'reference/assets').is_dir(),'Run scripts/fetch_assets.py first'
shutil.copytree(r/'libraries',out/'libraries')
env={**os.environ,'CAP_REFERENCE':str(r/'reference'),'CAP_SERVICE_FILE':str(a.service.resolve()),'CAP_KEY_FILE':str(a.key_file.resolve())}
subprocess.run([sys.executable,str(r/'src/run_study.py'),'--root',str(out),'--stage','evaluation','--run-name','confirmation','--workers',str(a.workers)],env=env,check=True)
subprocess.run([sys.executable,str(r/'src/analyze_study.py'),str(out/'runs/confirmation'),'--verify-videos'],env=env,check=True)
