"""Evaluate frozen models; simulator state is used only for scoring. Run from project root."""
import argparse,csv,json,hashlib,os
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--seeds',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists(): p.error('Choose new output directory')
    from scripts.observations import prepare_display,check_frame
    prepare_display()
    import test_model as official
    import gymnasium as gym
    from importlib.metadata import version
    from scripts.metrics import outcome
    expected={'tensorflow':'2.21.0','gymnasium':'1.4.0','highway-env':'1.12.1','numpy':'2.4.2'}
    assert {k:version(k) for k in expected}==expected, 'Package version mismatch'
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen=[a.model,Path('test_model.py'),Path('submission/agent.py'),Path('submission/models/best_model.keras')]; before={str(p):sha(p) for p in frozen}
    a.output.mkdir(parents=True); (a.output/'manifest.json').write_text(json.dumps({'frozen':before,'versions':expected,'seeds_sha256':sha(a.seeds)},indent=2))
    seeds=json.loads(a.seeds.read_text()); assert len(seeds)==300 and len(set(seeds))==300
    env=gym.make(official.ENV_ID,config=official.ENV_CONFIG)
    agent=official.Agent(env.action_space,env.observation_space);assert agent.load(a.model)
    def route():
        for x,y,_ in env.unwrapped.vehicle.route or []:
            if x.startswith('ir') and y.startswith('il'): return {1:'left',2:'straight',3:'right'}.get((int(y[2:])-int(x[2:]))%4,'unknown')
        return 'unknown'
    def summary(rows,turn_only):
        st=best=0;first=None
        for i,r in enumerate(rows,1):
            st=st+1 if r['outcome']=='success' and (not turn_only or r['route'] in ('left','right')) else 0;best=max(st,best)
            if st>=3 and first is None:first=i
        return {'episodes':len(rows),'successes':sum(r['outcome']=='success' for r in rows),'crashes':sum(r['outcome']=='collision' for r in rows),'timeouts':sum(r['outcome']=='timeout' for r in rows),'longest_streak':best,'first_pass_episode':first,'pass':best>=3,'route_successes':{k:sum(r['outcome']=='success' and r['route']==k for r in rows) for k in ('left','straight','right')}}
    all_rows=[]; summaries={}
    try:
        with (a.output/'episodes.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['suite','group','episode','seed','route','outcome','reward','steps']);w.writeheader()
            for suite,group,ss in [('official',0,list(range(1000,1030)))]+[('left',i+1,seeds[i*30:(i+1)*30]) for i in range(10)]:
                rows=[]
                for i,seed in enumerate(ss,1):
                    obs,_=env.reset(seed=seed);agent.reset();env.action_space.seed(seed);rt=route();assert rt!='unknown' and (suite!='left' or rt=='left')
                    crashed=False;reward=0.;steps=0
                    while True:
                        check_frame(obs);action=agent.act(obs);assert env.action_space.contains(action)
                        obs,r,t,tr,info=env.step(action);reward+=float(r);steps+=1;crashed|=bool(info.get('crashed',False) or env.unwrapped.vehicle.crashed)
                        if t or tr:break
                        if steps>1000:raise RuntimeError('step guard')
                    row=dict(suite=suite,group=group,episode=i,seed=seed,route=rt,outcome=outcome(env,crashed,t,tr),reward=reward,steps=steps);w.writerow(row);f.flush();rows.append(row);all_rows.append(row)
                    print(f'{suite} group={group} {i}/30 seed={seed} {row["outcome"]}',flush=True)
                summaries[f'{suite}_{group}']=summary(rows,suite=='official');(a.output/'partial.json').write_text(json.dumps(summaries,indent=2))
        result={'official':summaries['official_0'],'left_groups':[summaries[f'left_{i}'] for i in range(1,11)],'left_pass_groups':sum(summaries[f'left_{i}']['pass'] for i in range(1,11)),'left_successes':sum(summaries[f'left_{i}']['successes'] for i in range(1,11)),'frozen_integrity':before=={str(p):sha(p) for p in frozen}}
        assert result['frozen_integrity'];(a.output/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
    finally:env.close()
if __name__=='__main__':main()
