"""Evaluation diagnostics only; privileged simulator state never enters the policy."""
from collections import Counter
from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path
from scripts.observations import check_frame


@dataclass
class EpisodeResult:
    seed: int
    outcome: str
    reward: float
    steps: int
    seconds: float
    route: str
    is_turn: bool | None


def route_info(env):
    ego = env.unwrapped.vehicle
    route = getattr(ego, 'route', None) or []
    start = ego.lane_index[0]
    end = route[-1][1] if route else None
    if (isinstance(start, str) and isinstance(end, str)
            and start in {'o0','o1','o2','o3'} and end in {'o0','o1','o2','o3'}):
        delta = (int(end[1]) - int(start[1])) % 4
        return f'{start}->{end}', delta in (1, 3)
    return f'{start}->{end}', None


def outcome(env, crashed, terminated, truncated):
    base = env.unwrapped
    ego = base.vehicle
    if crashed or ego.crashed:
        return 'collision'
    if not ego.on_road:
        return 'offroad'
    if base.has_arrived(ego):
        return 'success'
    if truncated:
        return 'timeout'
    if terminated:
        return 'other_termination'
    return 'running'


def evaluate(env, policy, seeds, reset_policy=lambda: None):
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        check_frame(obs)
        env.action_space.seed(int(seed))
        reset_policy()
        route, is_turn = route_info(env)
        total, steps, crashed = 0.0, 0, False
        while True:
            action = policy(obs)
            if not env.action_space.contains(action):
                raise ValueError(f'Invalid action: {action}')
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            steps += 1
            crashed |= bool(info.get('crashed', False))
            if terminated or truncated:
                break
            if steps > 1000:
                raise RuntimeError('Environment failed to terminate')
        rows.append(EpisodeResult(int(seed), outcome(env, crashed, terminated, truncated),
                                  total, steps, steps / env.unwrapped.config['policy_frequency'],
                                  route, is_turn))
    return rows


def summarize(rows):
    if not rows:
        raise ValueError('No evaluation episodes')
    n = len(rows)
    counts = Counter(r.outcome for r in rows)
    turns = [r for r in rows if r.is_turn is True]
    successes = [r for r in rows if r.outcome == 'success']
    streak = longest = triples = 0
    for r in rows:
        streak = streak + 1 if r.outcome == 'success' and r.is_turn is True else 0
        longest = max(longest, streak)
        triples += int(streak >= 3)
    return dict(episodes=n, success_rate=counts['success']/n,
                collision_rate=counts['collision']/n, timeout_rate=counts['timeout']/n,
                offroad_rate=counts['offroad']/n, other_termination_rate=counts['other_termination']/n,
                turn_episodes=len(turns), unknown_route_episodes=sum(r.is_turn is None for r in rows),
                turn_success_rate=(sum(r.outcome=='success' for r in turns)/len(turns) if turns else None),
                mean_reward=sum(r.reward for r in rows)/n,
                mean_steps=sum(r.steps for r in rows)/n,
                mean_success_seconds=(sum(r.seconds for r in successes)/len(successes) if successes else None),
                longest_turn_success_streak=longest, consecutive_turn_success_windows=triples)


def selection_key(summary):
    # Success first, collision second, original reward only as tie-breaker.
    return (summary['success_rate'], -summary['collision_rate'], summary['mean_reward'])


def write_results(rows, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'episodes.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
    summary = summarize(rows)
    (directory/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary
