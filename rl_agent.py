import numpy as np
import random

def select_action(q_table, state, epsilon):
    x = state["x"]
    y = state["y"]

    if random.random() <= epsilon:
        return random.randrange(4)

    return np.argmax(q_table[y, x])