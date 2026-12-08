import numpy as np
import matplotlib.pyplot as plt
from gridworld import GridWorld
from genetic_algorithm import GRID_SIZE, LIFESPAN

# plot fitness across generations
def plot_fitness(history):
    generations = [
        entry["generation"] for entry in history
    ]

    average_fitness = [
        entry["average_fitness"] for entry in history
    ]

    best_fitness = [
        entry["best_fitness"] for entry in history
    ]

    plt.figure(figsize=(10, 6))

    plt.plot(generations, average_fitness,
             label="Average Fitness")

    plt.plot(generations, best_fitness,
             label="Best Fitness")

    plt.xlabel("Generation")
    plt.ylabel("Total Reward")
    plt.title("Fitness Across Generations")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("fitness_graph.png")
    plt.show()

    # Measuress how much learning changes the agent's policy
def calculate_policy_change(initial_q, learned_q):
    initial_policy = np.argmax(initial_q, axis=2)

    learned_policy = np.argmax(learned_q, axis=2)

    changed_actions = np.count_nonzero(
        initial_policy != learned_policy
    )

    total_states = initial_policy.size

    return changed_actions / total_states

# Plot policy changes across generations
def plot_policy_change(history):
    generations = []
    average_changes = []

    for entry in history:
        changes = []

        initial_population = entry["initial_population"]
        learned_population = entry["learned_population"]

        for initial_q, learned_q in zip(
            initial_population, learned_population
        ):
            change = calculate_policy_change(
                initial_q, learned_q
            )

            changes.append(change)

        generations.append(entry["generation"])

        average_changes.append(np.mean(changes) * 100)

    plt.figure(figsize=(10, 6))

    plt.plot(generations, average_changes,
             label="Average Policy Change")

    plt.xlabel("Generation")
    plt.ylabel("Policy Change (%)")
    plt.title("Policy Changes After Learning")
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("policy_change_graph.png")
    plt.show()


# evaluate an agent without learning
def evaluate_agent(q_table, world):
    state = world.reset()

    hazards = 0
    goals = 0

    actions = world.get_actions()

    for i in range(LIFESPAN):
        x = state["x"]
        y = state["y"]

        # choose the action with the highest q-value
        action_index = np.argmax(q_table[y, x])
        action = actions[action_index]

        state, reward = world.step(action)

        # count hazard penalties and goals
        if reward == -1:
            hazards += 1

        elif reward == 1:
            goals += 1

    return {
        "hazards": hazards,
        "goals": goals
    }

# compare behaviour before and after learning
def evaluate_behaviour(history, evaluate_agent):
    results = []

    for entry in history:
        initial_results = []
        learned_results = []

        for initial_q, learned_q in zip(
            entry["initial_population"],
            entry["learned_population"]
        ):
            initial_results.append(
                evaluate_agent(initial_q.copy())
            )

            learned_results.append(
                evaluate_agent(learned_q.copy())
            )

        results.append({
            "generation": entry["generation"],

            "initial_hazards": np.mean([
                r["hazards"] for r in initial_results
            ]),

            "learned_hazards": np.mean([
                r["hazards"] for r in learned_results
            ]),

            "initial_goals": np.mean([
                r["goals"] for r in initial_results
            ]),

            "learned_goals": np.mean([
                r["goals"] for r in learned_results
            ])
        })

    return results


# plot hazard and goal comparisons
def plot_behaviour(results):
    generations = [
        r["generation"] for r in results
    ]

    metrics = [
        ("hazards", "Hazard Encounters"),
        ("goals", "Goals Reached")
    ]

    for metric, label in metrics:
        initial = [
            r["initial_" + metric] for r in results
        ]

        learned = [
            r["learned_" + metric] for r in results
        ]

        plt.figure(figsize=(10, 6))

        plt.plot(generations, initial,
                 label="Before Learning")

        plt.plot(generations, learned,
                 label="After Learning")

        plt.xlabel("Generation")
        plt.ylabel(label)
        plt.title(label + " Across Generations")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(metric + "_comparison.png")
        plt.show()

    # temporary testing
if __name__ == "__main__":
    from genetic_algorithm import run_evolution

    # create a fixed gridworld
    world = GridWorld(
        size=GRID_SIZE,
        wall_probability=0.2,
        hazard_probability=0.1,
        state_includes_location=True,
        state_includes_sensory=False,
        randomize_each_trial=False
    )

    # mock training for testing only
    def mock_train_agent(q_table, lifespan):
        total_reward = np.random.randint(-50, 100)

        learned_q = q_table + np.random.uniform(
            -0.1, 0.1, q_table.shape
        )

        return total_reward, learned_q

    # evaluate agents in the same world
    def test_evaluate_agent(q_table):
        return evaluate_agent(q_table, world)

    # run the genetic algorithm
    final_population, history = run_evolution(
        mock_train_agent
    )

    # test real gridworld evaluation
    test_q = final_population[0].copy()

    print("Agent evaluation:",
          test_evaluate_agent(test_q))

    assert np.array_equal(test_q, final_population[0])

    # compare initial and learned behaviour
    results = evaluate_behaviour(
        history, test_evaluate_agent
    )

    assert len(results) == len(history)

    plot_fitness(history)
    plot_policy_change(history)
    plot_behaviour(results)

    print("All tests completed")