import random


def run_genetic(problem, budget, seed, population_size=30, elite=2,
                crossover_rate=0.85, mutation_rate=0.08):
    rng = random.Random(seed)
    dim = problem.dimension
    evaluations, history = 0, []

    def evaluate(x):
        nonlocal evaluations
        cost = problem.evaluate(x)["cost"]
        evaluations += 1
        history.append((evaluations, cost))
        return cost

    population = []
    for _ in range(min(population_size, budget)):
        x = problem.random_solution(rng)
        population.append((evaluate(x), x))

    while evaluations < budget:
        population.sort(key=lambda item: item[0])
        next_population = [(cost, x[:]) for cost, x in population[:elite]]
        while len(next_population) < population_size and evaluations < budget:
            def tournament():
                candidates = rng.sample(population, min(3, len(population)))
                return min(candidates, key=lambda item: item[0])[1]

            p1, p2 = tournament(), tournament()
            if rng.random() < crossover_rate:
                child = [p1[i] if rng.random() < 0.5 else p2[i]
                         for i in range(dim)]
            else:
                child = p1[:]
            for i in range(dim):
                if rng.random() < mutation_rate:
                    child[i] = min(1.0, max(0.0, child[i] + rng.gauss(0, 0.18)))
            next_population.append((evaluate(child), child))
        population = sorted(next_population, key=lambda item: item[0])

    population.sort(key=lambda item: item[0])
    return {"solution": population[0][1], "cost": population[0][0],
            "evaluations": evaluations, "history": history}


run = run_genetic
