import numpy as np
import random

def select_action(q_table, state, epsilon):
    x = state["x"]
    y = state["y"]

    if random.random() <= epsilon:
        return random.randrange(4)

    return np.argmax(q_table[y, x])

def update_q_value(q_table, state, action, reward, next_state, alpha, gamma):

    x = state["x"]
    y = state["y"]

    next_x = next_state["x"]
    next_y = next_state["y"]

    old_q = q_table[y, x, action]

    best_next_q = np.max(q_table[next_y, next_x])

    new_estimate = reward + gamma * best_next_q

    td_error = new_estimate - old_q

    q_table[y, x, action] += alpha * td_error


def train_agent(gridworld, initial_q_table, lifespan=500, alpha=0.1, gamma=0.9, epsilon=0.1):

    q_table = initial_q_table.copy()

    state = gridworld.reset()
    actions = gridworld.get_actions()
    total_reward = 0

    for _ in range(lifespan):

        action = select_action(q_table, state, epsilon)

        next_state, reward = gridworld.step(actions[action])

        update_q_value(q_table, state, action, reward, next_state, alpha, gamma)

        total_reward += reward

        state = next_state

    return total_reward, q_table