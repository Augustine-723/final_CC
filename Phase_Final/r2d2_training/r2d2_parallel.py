"""Four CPU actor processes, one learner, synchronous rollout waves; R2D2-style.
Run in the isolated course bundle. Never overwrite the official checkpoint.
"""
import argparse, csv, hashlib, json, multiprocessing as mp, os, queue, traceback
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2)+'\n'); t.replace(p)

def worker(rank, inbox, outbox, initial):
    try:
        os.environ['CUDA_VISIBLE_DEVICES']='-1'
        os.environ['TF_NUM_INTEROP_THREADS']='1'
        os.environ['TF_NUM_INTRAOP_THREADS']='1'
        import numpy as np
        import tensorflow as tf
        from train import make_env
        from train_recurrent import Actor, make_step
        from scripts.metrics import outcome
        from scripts.observations import check_frame
        from submission.agent import build_recurrent_network
        env=make_env(); actor=Actor(env)
        model=build_recurrent_network(env.action_space.n,dueling=True,auxiliary=True)
        model.set_weights(tf.keras.models.load_model(initial,compile=False).get_weights())
        infer=make_step(model)
        while True:
            job=inbox.get()
            if job is None: break
            wave,seed,weights,eps=job
            model.set_weights(weights); actor.reset(seed); env.action_space.seed(seed)
            rng=np.random.default_rng(np.random.SeedSequence([seed,rank])); done=False
            while not done:
                check_frame(actor.frames[-1].transpose(2,0,1))
                greedy, states=infer(actor.frames[-1][None],actor.state[None])
                action=actor.choose_action(greedy.numpy()[0],rng,env.action_space.n,eps,1)
                done=actor.step(action,states.numpy()[0],'arrival',.05)
                if len(actor.actions)>1000: raise RuntimeError('actor exceeded step guard')
            ego=env.unwrapped.vehicle
            status='collision' if ego.crashed else 'offroad' if not ego.on_road else 'success' if env.unwrapped.has_arrived(ego) else 'not_arrived'
            outbox.put(('ok',rank,os.getpid(),wave,seed,eps,status,actor.total,actor.trajectory().__dict__))
        env.close()
    except BaseException:
        outbox.put(('error',rank,traceback.format_exc()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',type=int,default=16)
    p.add_argument('--actors',type=int,default=4);p.add_argument('--updates-per-wave',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--seed',type=int,default=66000)
    p.add_argument('--validation-seed',type=int,default=67000);p.add_argument('--validation-episodes',type=int,default=30)
    p.add_argument('--confirm-development-seeds',action='store_true');p.add_argument('--actor-timeout',type=int,default=1200)
    a=p.parse_args()
    if not a.confirm_development_seeds or a.output.exists() or a.actors<2 or a.episodes<a.actors or a.episodes%a.actors or min(a.updates_per_wave,a.batch_size,a.validation_episodes,a.actor_timeout)<1 or a.seed<0 or a.seed+a.episodes>a.validation_seed: p.error('Use unused development ranges, a new output directory, and complete actor waves.')
    os.environ.setdefault('SDL_VIDEODRIVER','offscreen');os.environ.setdefault('SDL_AUDIODRIVER','dummy');os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH','true')
    import numpy as np
    import tensorflow as tf
    from importlib.metadata import version
    from train import make_env
    from train_recurrent import make_update
    from sequence_replay import SequenceReplay,Trajectory
    from submission.agent import Agent,build_recurrent_network
    from scripts.metrics import evaluate,write_results
    versions={k:version(k) for k in ('tensorflow','gymnasium','highway-env','numpy')}
    if versions!={'tensorflow':'2.21.0','gymnasium':'1.4.0','highway-env':'1.12.1','numpy':'2.4.2'}: raise RuntimeError(versions)
    initial=Path('runs/left_r2d2/best_model.keras').resolve(); official=Path('submission/models/best_model.keras')
    frozen=[initial,official,Path('submission/agent.py'),Path('test_model.py')]; before={str(x):sha(x) for x in frozen}
    if before[str(official)]!='5f78f930283df28affc3fa0c26d6b8b597de7ee9e129c3ce1aad630cd56a6051': raise RuntimeError('Official checkpoint mismatch')
    if before[str(initial)]!='118f423935564c5b40990e428fd7fe4b4e61025117f5cd456c4c24103bdff863': raise RuntimeError('Initial checkpoint mismatch')
    a.output.mkdir(parents=True); tf.keras.utils.set_random_seed(a.seed)
    dump(a.output/'manifest.json',dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},versions=versions,frozen=before,learner_pid=os.getpid(),gpu=[str(x) for x in tf.config.list_physical_devices('GPU')],burn_in=10,unroll=12,n_step=5,gamma=.99,replay_alpha=.6,replay_beta=.4,target_sync_updates=8,actor_sync='every rollout wave',method='synchronous multi-process R2D2-style hybrid; no asynchronous claim'))
    env=make_env(); online=build_recurrent_network(env.action_space.n,dueling=True,auxiliary=True);target=build_recurrent_network(env.action_space.n,dueling=True,auxiliary=True)
    online.set_weights(tf.keras.models.load_model(initial,compile=False).get_weights()); target.set_weights(online.get_weights()); starting=[v.copy() for v in online.get_weights()]
    update=make_update(online,target,tf.keras.optimizers.Adam(3e-5),5,10,True,True)
    replay=SequenceReplay(1500,10,12,5,.99,np.random.default_rng(a.seed),True)
    ctx=mp.get_context('spawn'); outbox=ctx.Queue(); inboxes=[ctx.Queue(1) for _ in range(a.actors)]; workers=[]
    updates=target_sync=0; actor_pids={}; prefix_samples=0; priority_changes=0
    try:
        for rank in range(a.actors):
            proc=ctx.Process(target=worker,args=(rank,inboxes[rank],outbox,str(initial)));proc.start();workers.append(proc)
        with (a.output/'actors.csv').open('w',newline='') as af,(a.output/'learner.csv').open('w',newline='') as lf:
            aw=csv.writer(af);lw=csv.writer(lf);aw.writerow(['wave','actor','pid','seed','epsilon','status','reward','steps','policy_version']);lw.writerow(['wave','update','loss','replay_windows','prefix_samples','priority_changes','target_syncs']);af.flush();lf.flush()
            for wave in range(a.episodes//a.actors):
                weights=online.get_weights(); policy_version=updates
                for rank, inbox in enumerate(inboxes):
                    eps=.05+.15*rank/(a.actors-1); inbox.put((wave,a.seed+wave*a.actors+rank,weights,eps))
                received=[]
                for _ in workers:
                    try: result=outbox.get(timeout=a.actor_timeout)
                    except queue.Empty: raise RuntimeError(f'Actor timeout; exit codes {[x.exitcode for x in workers]}')
                    if result[0]!='ok': raise RuntimeError(str(result))
                    received.append(result)
                for _,rank,pid,_,seed,eps,status,reward,data in sorted(received,key=lambda x:x[1]):
                    if rank in actor_pids and actor_pids[rank]!=pid: raise RuntimeError('Actor PID changed')
                    actor_pids[rank]=pid;tr=Trajectory(**data);replay.add(tr);aw.writerow([wave,rank,pid,seed,eps,status,reward,len(tr.actions),policy_version]);af.flush();print(f'wave={wave} actor={rank} pid={pid} seed={seed} {status} steps={len(tr.actions)}',flush=True)
                if len(replay)>=a.batch_size:
                    for _ in range(a.updates_per_wave):
                        ids,batch=replay.sample(a.batch_size,.4,one_step=True); prefix_samples+=int(np.count_nonzero(batch[1]));old=replay.priorities.copy();loss,prior=update(*batch);v=float(loss.numpy());pr=prior.numpy()
                        if not np.isfinite(v) or not np.isfinite(pr).all(): raise RuntimeError('Nonfinite learner update')
                        replay.update_priorities(ids,pr);priority_changes+=int(np.count_nonzero(old!=replay.priorities));updates+=1
                        if updates%8==0: target.set_weights(online.get_weights());target_sync+=1
                        lw.writerow([wave,updates,v,len(replay),prefix_samples,priority_changes,target_sync]);lf.flush();print(f'learner update={updates} loss={v:.6f}',flush=True)
                online.save(a.output/f'wave_{wave+1:03d}.keras')
        for inbox in inboxes: inbox.put(None)
        for proc in workers: proc.join(timeout=30)
        if any(proc.exitcode!=0 for proc in workers): raise RuntimeError('Actor shutdown failed')
        candidate=a.output/'candidate.keras';online.save(candidate)
        changed=any(np.any(x!=y) for x,y in zip(starting,online.get_weights()))
        summaries={}
        for label,path in [('baseline',official),('candidate',candidate)]:
            ag=Agent(env.action_space,env.observation_space);assert ag.load(path)
            rows=[]
            for seed in range(a.validation_seed,a.validation_seed+a.validation_episodes):
                rows.extend(evaluate(env,ag.act,[seed],ag.reset));print(f'validation {label} {len(rows)}/{a.validation_episodes} {rows[-1].outcome}',flush=True)
            summaries[label]=write_results(rows,a.output/label)
        integrity=before=={str(x):sha(x) for x in frozen}
        proof=dict(actor_pids=actor_pids,learner_pid=os.getpid(),episodes=a.episodes,updates=updates,target_syncs=target_sync,burn_in_nonempty_samples=prefix_samples,priority_changes=priority_changes,actor_weight_versions=sorted({int(row['policy_version']) for row in csv.DictReader((a.output/'actors.csv').open())}),weights_changed=changed,frozen_integrity=integrity,candidate_sha256=sha(candidate),validation=summaries)
        proof['architecture_smoke_pass']=len(set(actor_pids.values()))==a.actors and os.getpid() not in actor_pids.values() and updates>0 and target_sync>0 and prefix_samples>0 and priority_changes>0 and len(proof['actor_weight_versions'])>1 and changed and integrity
        dump(a.output/'proof.json',proof);print(json.dumps(proof,indent=2),flush=True)
    finally:
        for proc in workers:
            if proc.is_alive(): proc.terminate();proc.join()
        env.close()
        if before!={str(x):sha(x) for x in frozen}: raise RuntimeError('Frozen files changed')
if __name__=='__main__': main()
