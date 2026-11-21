import random


def run_immune(problem, budget, seed, population_size=20, selected=5):
    rng = random.Random(seed)
    dim = problem.dimension
    evaluations, history = 0, []
    population = []

    def evaluate(x):
        nonlocal evaluations
        cost = problem.evaluate(x)["cost"]
        evaluations += 1
        history.append((evaluations, cost))
        return cost

    for _ in range(min(population_size, budget)):
        x = problem.random_solution(rng)
        population.append((evaluate(x), x))

    while evaluations < budget:
        population.sort(key=lambda item: item[0])
        parents = population[:min(selected, len(population))]
        clones = []
        # Mais clones para anticorpos de maior afinidade (menor custo).
        for rank, (cost, antibody) in enumerate(parents):
            clone_count = max(1, (len(parents) - rank) * 3)
            mutation_strength = 0.04 + 0.22 * (rank / max(1, len(parents) - 1))
            for _ in range(clone_count):
                if evaluations >= budget:
                    break
                clone = antibody[:]
                for j in range(dim):
                    if rng.random() < 0.35 + mutation_strength:
                        clone[j] = min(1.0, max(0.0, clone[j] + rng.gauss(0, mutation_strength)))
                clones.append((evaluate(clone), clone))
        if clones:
            population = sorted(population + clones, key=lambda item: item[0])[:population_size]
        else:
            break

    population.sort(key=lambda item: item[0])
    return {"solution": population[0][1], "cost": population[0][0],
            "evaluations": evaluations, "history": history}


run = run_immune
