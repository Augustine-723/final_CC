
import gymnasium as gym
import highway_env
import numpy as np

from submission.agent import Agent


# 必須與 train.py 使用相同的環境設定
ENV_ID = "intersection-v0"

ENV_CONFIG = {
    "observation": {
        "type": "GrayscaleObservation",
        "observation_shape": (64, 64),
        "stack_size": 4,
        "weights": [0.2989, 0.5870, 0.1140],
    },
    "screen_width": 600,
    "screen_height": 600,
    "policy_frequency": 5,
    "duration": 40,
    "destination": None,
}

MODEL_PATH = "submission/models"
TEST_EPISODES = 30


def main():

    # 建立與訓練時相同的環境
    env = gym.make(
        ENV_ID,
        config=ENV_CONFIG
    )

    # 建立 Agent
    agent = Agent(
        env.action_space,
        env.observation_space
    )

    # 載入訓練完成的模型
    loaded = agent.load(MODEL_PATH)

    if not loaded:
        raise RuntimeError("模型載入失敗！")

    print("Model loaded successfully!")
    print("Model:", MODEL_PATH)
    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)

    rewards = []
    steps_list = []
    crash_count = 0

    # 開始測試
    for episode in range(TEST_EPISODES):

        observation, info = env.reset(seed=episode + 1000)
        agent.reset()

        total_reward = 0
        steps = 0
        crashed = False

        while True:

            # 使用訓練好的模型選擇動作
            action = agent.act(observation)

            # 執行動作
            observation, reward, terminated, truncated, info = env.step(action)

            total_reward += float(reward)
            steps += 1

            if info.get("crashed", False):
                crashed = True

            if terminated or truncated:
                break

        rewards.append(total_reward)
        steps_list.append(steps)

        if crashed:
            crash_count += 1

        print(
            f"Episode {episode + 1:2d}/{TEST_EPISODES} | "
            f"Reward={total_reward:8.3f} | "
            f"Steps={steps:3d} | "
            f"Crashed={crashed}"
        )

    # 統計測試結果
    print("\n========== Evaluation Results ==========")

    print(f"Test episodes : {TEST_EPISODES}")
    print(f"Average reward: {np.mean(rewards):.3f}")
    print(f"Best reward   : {np.max(rewards):.3f}")
    print(f"Worst reward  : {np.min(rewards):.3f}")
    print(f"Average steps : {np.mean(steps_list):.1f}")

    print(
        f"Crash count   : {crash_count}/{TEST_EPISODES}"
    )

    print(
        f"Crash rate    : {crash_count / TEST_EPISODES * 100:.1f}%"
    )

    env.close()


if __name__ == "__main__":
    main()
