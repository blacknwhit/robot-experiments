"""Single-node launcher for one 128Q control. Never submits scheduler jobs."""
import argparse
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"scripts"))
from configure import render


def prepare(home, mode, gpus, init, phase, tag):
    label = f"query-{mode}-{init}-{tag}"
    smoke = phase == "smoke"
    recipes = []
    for step in ((2,3) if smoke else (70000,)):
        run = label + ("-smoke" if smoke else "")
        cfg = render("query_fixed",home,run,gpus,stop=step,smoke=smoke,
                     future_control=mode,control_init=init)
        path = ROOT/"resolved"/f"{run}-{step}.yaml"
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            if yaml.safe_load(path.read_text()) != cfg:
                raise ValueError(f"Recipe changed. Use another tag or checkout: {path}")
        else:
            with path.open("x") as f:
                yaml.safe_dump(cfg,f,sort_keys=False)
        recipes.append((path,Path(cfg["run_root_dir"])/run,step))
    return recipes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("pixel","sparse","dense"))
    parser.add_argument("phase",choices=("dry","smoke","train"))
    parser.add_argument("--home",type=Path,required=True)
    parser.add_argument("--gpus",type=int,choices=(2,4,8),default=8)
    parser.add_argument("--init",choices=("portable","before-time-mlp"),default="portable")
    parser.add_argument("--tag",default="s42",help="Run label only. Seed is always 42.")
    a = parser.parse_args()
    for path,run,step in prepare(a.home,a.mode,a.gpus,a.init,a.phase,a.tag):
        print(f"RECIPE {path} OUTPUT {run}",flush=True)
        cmd = [sys.executable,str(ROOT/"scripts/train_or_resume.py"),"--config",str(path)]
        if a.phase=="dry":
            cmd.append("--dry-run")
        if a.phase=="smoke":
            marker=run/"checkpoints"/f"checkpoint-{step}"/"PORTABLE_COMPLETE.json"
            if step==2 and run.exists():
                raise FileExistsError(f"Use a fresh --tag for this two-launch smoke: {run}")
            if step==3 and not run.exists():
                raise FileNotFoundError(run)
        subprocess.run(cmd,cwd=ROOT,check=True)
        if a.phase=="smoke" and not marker.is_file():
            raise FileNotFoundError(marker)


if __name__=="__main__":
    main()
