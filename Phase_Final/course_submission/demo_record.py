"""Record known consecutive course episodes for demonstration, not a new test."""
import json,subprocess,shutil
from pathlib import Path
from scripts.observations import prepare_display,check_frame
prepare_display()
import gymnasium as gym
import test_model as official
from scripts.metrics import outcome

def main():
    if not shutil.which('ffmpeg'):raise RuntimeError('Install ffmpeg first')
    out=Path('demo_output');out.mkdir(exist_ok=False)
    env=gym.make(official.ENV_ID,config=official.ENV_CONFIG,render_mode='rgb_array');ag=official.Agent(env.action_space,env.observation_space);assert ag.load(official.MODEL_PATH)
    rows=[]
    try:
        for seed in (1017,1018,1019,1020,1021):
            obs,_=env.reset(seed=seed);ag.reset();env.action_space.seed(seed);crashed=False;steps=0
            frame=env.render();h,w=frame.shape[:2];path=out/f'seed_{seed}.mp4'
            proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}','-framerate','5','-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE)
            try:
                proc.stdin.write(frame.tobytes())
                while True:
                    check_frame(obs);obs,r,t,tr,info=env.step(ag.act(obs));steps+=1;crashed|=bool(info.get('crashed',False) or env.unwrapped.vehicle.crashed);proc.stdin.write(env.render().tobytes())
                    if t or tr:break
                    if steps>1000:raise RuntimeError('step guard')
            finally:proc.stdin.close();rc=proc.wait()
            if rc:raise RuntimeError('ffmpeg failed')
            rows.append({'seed':seed,'outcome':outcome(env,crashed,t,tr),'steps':steps});print(rows[-1],flush=True)
        (out/'results.json').write_text(json.dumps(rows,indent=2));(out/'concat.txt').write_text(''.join(f"file 'seed_{r['seed']}.mp4'\n" for r in rows));subprocess.run(['ffmpeg','-loglevel','error','-f','concat','-safe','0','-i',str(out/'concat.txt'),'-c','copy',str(out/'course_demo.mp4')],check=True)
    finally:env.close()
if __name__=='__main__':main()
