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


# Test population creation
if __name__ == "__main__":
    population = create_population()

    print("Population size:", len(population))
    print("Q-table shape:", population[0].shape)
    print("First agent's Q-table:")
    print(population[0])

    # Test genetic algorithm
if __name__ == "__main__":
    population = create_population()

    print("Population size:", len(population))
    print("Q-table shape:", population[0].shape)

    # Temporary fitness scores for testing
    fitness = np.random.randint(0, 100, POPULATION_SIZE)

    print("Fitness scores:", fitness)

    # Test parent selection
    parent1, parent2 = select_parents(population, fitness)

    print("Parent 1 shape:", parent1.shape)
    print("Parent 2 shape:", parent2.shape)