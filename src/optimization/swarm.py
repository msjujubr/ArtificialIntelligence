import random


def run_swarm(problem, budget, seed, swarm_size=20, inertia=0.65, c1=1.4, c2=1.4):
    rng = random.Random(seed)
    dim = problem.dimension
    count = min(swarm_size, budget)
    positions = [[rng.random() for _ in range(dim)] for _ in range(count)]
    velocities = [[rng.uniform(-0.15, 0.15) for _ in range(dim)] for _ in range(count)]
    evaluations, history = 0, []
    pbest = []
    gbest, gbest_cost = None, float("inf")

    for i, pos in enumerate(positions):
        if evaluations >= budget:
            break
        cost = problem.evaluate(pos)["cost"]
        evaluations += 1
        history.append((evaluations, cost))
        pbest.append((pos[:], cost))
        if cost < gbest_cost:
            gbest, gbest_cost = pos[:], cost

    while evaluations < budget:
        for i in range(count):
            if evaluations >= budget:
                break
            for d in range(dim):
                r1, r2 = rng.random(), rng.random()
                velocities[i][d] = (
                    inertia * velocities[i][d]
                    + c1 * r1 * (pbest[i][0][d] - positions[i][d])
                    + c2 * r2 * (gbest[d] - positions[i][d])
                )
                velocities[i][d] = max(-0.25, min(0.25, velocities[i][d]))
                positions[i][d] = max(0.0, min(1.0, positions[i][d] + velocities[i][d]))
            cost = problem.evaluate(positions[i])["cost"]
            evaluations += 1
            history.append((evaluations, cost))
            if cost < pbest[i][1]:
                pbest[i] = (positions[i][:], cost)
            if cost < gbest_cost:
                gbest, gbest_cost = positions[i][:], cost

    return {"solution": gbest, "cost": gbest_cost,
            "evaluations": evaluations, "history": history}


run = run_swarm
