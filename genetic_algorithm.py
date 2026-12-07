import numpy as np

# Genetic algorithm settings
POPULATION_SIZE = 20
GRID_SIZE = 5
NUM_ACTIONS = 4
MUTATION_RATE = 0.1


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

# Test genetic algorithm
if __name__ == "__main__":
    population = create_population()

    print("Population size:", len(population))
    print("Q-table shape:", population[0].shape)

    # Temporary fitness scores for testing
    fitness = np.random.randint(0, 100, POPULATION_SIZE)

    # Test parent selection
    parent1, parent2 = select_parents(population, fitness)

    print("Parent 1 shape:", parent1.shape)
    print("Parent 2 shape:", parent2.shape)

    # Test crossover
    child = crossover(parent1, parent2)

    assert np.all((child == parent1) | (child == parent2))

    print("Child shape:", child.shape)

    # Test mutation
    mutated_child = mutate(child)

    print("Mutated child shape:", mutated_child.shape)
    print("Number of mutated values:",
          np.count_nonzero(child != mutated_child))

    # Test next generation
    new_population = create_next_generation(population, fitness)

    print("New population size:", len(new_population))
    print("New Q-table shape:", new_population[0].shape)

    assert len(new_population) == POPULATION_SIZE

    assert all(agent.shape == (GRID_SIZE, GRID_SIZE, NUM_ACTIONS)
               for agent in new_population)

    print("All tests completed")