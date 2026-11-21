import argparse
from src.experiment import run_experiments
from src.problem import NumberGuessingProblem


def main():
    parser = argparse.ArgumentParser(description="Projeto 22 — Adivinhação de números")
    parser.add_argument("--instances", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--budget", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--demo", action="store_true",
                        help="Mostra a árvore equilibrada para N=16 e encerra.")
    args = parser.parse_args()

    if args.demo:
        problem = NumberGuessingProblem(16)
        solution = problem.balanced_solution()
        print("Árvore equilibrada:")
        print(problem.tree_as_dict(solution))
        print("Métricas:", problem.evaluate(solution))
        return
    run_experiments(tuple(args.instances), args.runs, args.budget, args.seed)


if __name__ == "__main__":
    main()