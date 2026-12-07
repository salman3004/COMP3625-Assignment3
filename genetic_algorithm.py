import numpy as np

# Genetic algorithm settings
POPULATION_SIZE = 20
GRID_SIZE = 5
NUM_ACTIONS = 4
MUTATION_RATE = 0.1
NUM_GENERATIONS = 50
LIFESPAN = 500

# Create random starting Q-tables
def create_population():
    population = []

    for i in range(POPULATION_SIZE):
        q_table = np.random.uniform(
            -0.1, 0.1, (GRID_SIZE, GRID_SIZE, NUM_ACTIONS)
        )

        population.append(q_table)

    return population


# Select parents using tournament selection
def select_parents(population, fitness):
    parents = []

    for i in range(2):
        candidates = np.random.choice(
            len(population), 3, replace=False
        )

        best = candidates[0]

        for candidate in candidates:
            if fitness[candidate] > fitness[best]:
                best = candidate

        parents.append(population[best].copy())

    return parents[0], parents[1]


#combine two parents to create a child
def crossover(parent1, parent2):
    mask = np.random.rand(*parent1.shape) < 0.5

    child = np.where(mask, parent1, parent2)

    return child


#randomly change some of the child's Q-values
def mutate(child):
    child = child.copy()

    mask = np.random.rand(*child.shape) < MUTATION_RATE

    child[mask] += np.random.uniform(
        -0.1, 0.1, size=np.sum(mask)
    )

    return child


# Create a new generation of agents
def create_next_generation(population, fitness):
    new_population = []

    while len(new_population) < POPULATION_SIZE:
        parent1, parent2 = select_parents(population, fitness)

        child = crossover(parent1, parent2)

        child = mutate(child)

        new_population.append(child)

    return new_population


#Evaluate every agent in the population
def evaluate_fitness(population, train_agent):
    fitness = []
    learned_population = []

    for agent in population:

        # Preserve the original Q-table
        initial_q_table = agent.copy()

        # Train the agent during its lifetime
        total_reward, learned_q_table = train_agent(
            initial_q_table, LIFESPAN
        )

        fitness.append(total_reward)
        learned_population.append(learned_q_table.copy())

    return fitness, learned_population

#Run the genetic algorithm
def run_evolution(train_agent):
    population = create_population()
    history = []

    for generation in range(NUM_GENERATIONS):

        # Evaluate the current population
        fitness, learned_population = evaluate_fitness(
            population, train_agent
        )

        # Record generation results
        average_fitness = np.mean(fitness)
        best_fitness = np.max(fitness)

        history.append({
            "generation": generation + 1,
            "average_fitness": average_fitness,
            "best_fitness": best_fitness,
            "initial_population": [
                agent.copy() for agent in population
            ],
            "learned_population": learned_population,
            "fitness": fitness.copy()
        })

        print(
            f"Generation {generation + 1}: "
            f"Average fitness = {average_fitness:.2f}, "
            f"Best fitness = {best_fitness:.2f}"
        )

        # Create the next generation
        if generation < NUM_GENERATIONS - 1:
            population = create_next_generation(
                population, fitness
            )

    return population, history


# Test genetic algorithm
if __name__ == "__main__":

    # Temporary function for testing only
    def mock_train_agent(q_table, lifespan):
        total_reward = np.random.randint(-50, 100)

        learned_q_table = q_table + np.random.uniform(
            -0.1, 0.1, q_table.shape
        )

        return total_reward, learned_q_table

    # Test the complete evolution process
    final_population, history = run_evolution(
        mock_train_agent
    )

    assert len(final_population) == POPULATION_SIZE
    assert len(history) == NUM_GENERATIONS

    assert all(
        agent.shape == (GRID_SIZE, GRID_SIZE, NUM_ACTIONS)
        for agent in final_population
    )

    print("\nFinal population size:", len(final_population))
    print("Generations completed:", len(history))
    print("All tests completed")