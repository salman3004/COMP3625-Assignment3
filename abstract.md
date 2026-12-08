# Abstract

The main idea of this assignment was to understand and check for the Baldwin Effect, which is whether learned behaviours by agents in their life can be passed down to future generations as inherited behaviours without directly inheriting learned information. Using reinforcement learning and genetic algorithms, we ran an experiment in a 5x5 Gridworld where there are walls, hazards, and a goal cells. The idea was to see use location based agents to reach the goal as many times in a lifetime of 500 steps. 

Agents were made using a location based Q-learning algorithm. They used a episolon-greedy action selection algorithm for their selection of moves. We started with a population of 20 total agents who initially all had randomly generated Q-tables as their genetic information. The genetic algorithm used tournament selection, a uniform crossover and a 10% mutation rate for each generation. The learned/modified Q-tables were not passed, instead to check for the Baldwin effect, we made sure to only pass the original Q-tables of the agents. This experiement was ran for 50 generations and the behaviours of the agents were analayzed before and after the learning process. Fitness was calculated using +1 for reaching goal, and -1 for hitting hazards. 

Our results showed us that the average fitness increased from 0 to 52.25 and the maximum value was 59. The early generations relied on learning to reach their goal, but later generations were able to reach their goals before the learning process. In generation 50, agents reached their goals an average of 47 times before learning and 62 times after the learning process. The agents changed their perferred directoins way less as generations  progressed, decreasing from 11% to 4.5% suggesting that later generations were born with better knowledge of how to move around the maze.

However, all of these findings indicate that the agents were born with an increased knowledge of how to accomplish their goal and thus exhibited early signs of the Baldwin effect, but these findings do not necessarily prove the Baldwin effect, as we only tested one constant environment and therefore cannot fully determine the contribution of learning to the inherited behavior.


Figures
Figure 1: Average and best fitness across 50 generations. The increasing average fitness shows that the population improved through evolution.
Figure 2: Average number of goals reached before and after learning. Later generations increasingly demonstrate goal-reaching behaviour before learning, suggesting possible genetic assimilation.
