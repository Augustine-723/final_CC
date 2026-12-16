"""Independent diagnostic; imports the original official test configuration."""
import csv
import json
import math
from pathlib import Path
import gymnasium as gym
import test_model as official


def route_label(env):
    v = env.unwrapped.vehicle
    route = list(v.route or [])
    for a, b, _ in route:
        if a.startswith('ir') and b.startswith('il'):
            delta = (int(b[2:]) - int(a[2:])) % 4
            return {1: 'left', 2: 'straight', 3: 'right'}.get(delta, 'unknown'), repr(route)
    return 'unknown', repr(route)


def main():
    env = gym.make(official.ENV_ID, config=official.ENV_CONFIG)
    rows = []
    streak = best = 0
    best_seeds = []
    current = []
    try:
        agent = official.Agent(env.action_space, env.observation_space)
        if not agent.load(official.MODEL_PATH):
            raise RuntimeError('Model load failed')
        with open('course_turn_results.csv', 'w', newline='') as f:
            fields = ['episode','seed','route','planned_route','reward','steps','crashed','arrived','terminated','truncated','turn_success','streak']
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for i in range(official.TEST_EPISODES):
                seed = 1000 + i
                obs, info = env.reset(seed=seed)
                agent.reset()
                route, planned = route_label(env)
                crashed = False
                reward = 0.0
                steps = 0
                while True:
                    obs, r, terminated, truncated, info = env.step(agent.act(obs))
                    reward += float(r)
                    steps += 1
                    crashed |= bool(info.get('crashed', False) or env.unwrapped.vehicle.crashed)
                    if terminated or truncated:
                        break
                arrived = bool(env.unwrapped.has_arrived(env.unwrapped.vehicle))
                success = arrived and not crashed and route in ('left', 'right')
                if success:
                    current.append(seed)
                else:
                    current = []
                streak = len(current)
                if streak > best:
                    best = streak
                    best_seeds = current.copy()
                row = dict(episode=i+1,seed=seed,route=route,planned_route=planned,reward=reward,steps=steps,crashed=crashed,arrived=arrived,terminated=bool(terminated),truncated=bool(truncated),turn_success=success,streak=streak)
                writer.writerow(row)
                f.flush()
                rows.append(row)
                print(f'{i+1:02d} seed={seed} route={route} arrived={arrived} crashed={crashed} steps={steps} streak={streak}', flush=True)
        summary = dict(episodes=len(rows),crashes=sum(r['crashed'] for r in rows),unknown_routes=sum(r['route']=='unknown' for r in rows),longest_consecutive_turns=best,best_seeds=best_seeds,three_turns_pass=best>=3)
        Path('course_turn_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        print(json.dumps(summary, indent=2))
    finally:
        env.close()

if __name__ == '__main__':
    main()
