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




# Test population creation
if __name__ == "__main__":
    population = create_population()

    print("Population size:", len(population))
    print("Q-table shape:", population[0].shape)
    print("First agent's Q-table:")
    print(population[0])