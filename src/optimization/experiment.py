import csv
import json
import statistics
import time
from pathlib import Path

from .problem import NumberGuessingProblem
from .genetic import run_genetic
from .swarm import run_swarm
from .immune import run_immune

ALGORITHMS = {
    "AG": run_genetic,
    "PSO": run_swarm,
    "CLONALG": run_immune,
}


def _load_existing_histories(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _merge_histories(existing: list[dict], new_entries: list[dict]) -> list[dict]:
    def key(entry: dict):
        return (
            entry.get("instance_n"),
            entry.get("algorithm"),
            entry.get("run"),
            entry.get("seed"),
        )

    merged = [item for item in existing]
    index_by_key = {key(item): idx for idx, item in enumerate(merged)}

    for entry in new_entries:
        k = key(entry)
        if k in index_by_key:
            merged[index_by_key[k]] = entry
        else:
            index_by_key[k] = len(merged)
            merged.append(entry)

    return merged


def run_experiments(instances=(4, 8, 16), runs=10, budget=3000, seed=2026):
    if runs < 10:
        print("AVISO: o PDF exige no mínimo 10 execuções independentes; "
              "este modo reduzido serve apenas para teste.")[cite: 1]

    all_rows = []
    new_histories = []
    for n in instances:
        problem = NumberGuessingProblem(n)[cite: 1, 4]
        for alg_index, (name, algorithm) in enumerate(ALGORITHMS.items()):[cite: 1]
            for run_no in range(1, runs + 1):[cite: 1]
                run_seed = seed + n * 10000 + alg_index * 1000 + run_no[cite: 1]
                start = time.perf_counter()[cite: 1]
                result = algorithm(problem, budget, run_seed)[cite: 1, 2, 3, 5]
                elapsed = time.perf_counter() - start[cite: 1]
                metrics = problem.evaluate(result["solution"])[cite: 1, 4]
                row = {
                    "instance_n": n,
                    "algorithm": name,
                    "run": run_no,
                    "seed": run_seed,
                    "best_cost": result["cost"],
                    "average_questions": metrics["average_questions"],
                    "max_questions": metrics["max_questions"],
                    "nodes": metrics["nodes"],
                    "feasible": metrics["feasible"],
                    "evaluations": result["evaluations"],
                    "seconds": elapsed,
                }[cite: 1, 2, 3, 4, 5]
                all_rows.append(row)[cite: 1]
                new_histories.append({
                    "instance_n": n,
                    "algorithm": name,
                    "run": run_no,
                    "seed": run_seed,
                    "history": [
                        {"evaluations": ev, "cost": c}
                        for ev, c in result.get("history", [])
                    ],
                })[cite: 1, 2, 3, 5]
                print(f"N={n:2} | {name:7} | execução {run_no:02}/{runs} | "
                      f"média={metrics['average_questions']:.4f} | "
                      f"avaliações={result['evaluations']}")[cite: 1, 2, 3, 4, 5]

    out = Path("results/tables")
    out.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with (out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)[cite: 1]

    summary = []
    for n in instances:
        for name in ALGORITHMS:
            alg_rows = [
                r for r in all_rows
                if r["instance_n"] == n and r["algorithm"] == name
            ]
            if alg_rows:
                values = [r["best_cost"] for r in alg_rows]
                feasible_count = sum(1 for r in alg_rows if r["feasible"])
                summary.append({
                    "instance_n": n,
                    "algorithm": name,
                    "best": min(values),
                    "mean": statistics.mean(values),
                    "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                    "feasibility_rate": feasible_count / len(alg_rows),
                })

    if summary:
        with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    histories_path = results_dir / "histories.json"
    existing_histories = _load_existing_histories(histories_path)
    histories = _merge_histories(existing_histories, new_histories)
    with histories_path.open("w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2, ensure_ascii=False)

    _plot_summary(summary)
    _plot_convergence(histories, instances)
    return all_rows, summary


def _plot_summary(summary):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    folder = Path("results/figures")
    folder.mkdir(parents=True, exist_ok=True)
    for n in sorted({r["instance_n"] for r in summary}):
        rows = [r for r in summary if r["instance_n"] == n]
        plt.figure()
        plt.bar([r["algorithm"] for r in rows], [r["mean"] for r in rows],
                yerr=[r["std"] for r in rows], capsize=4)
        plt.title(f"Comparação dos algoritmos — N={n}")
        plt.xlabel("Algoritmo")
        plt.ylabel("Número médio de perguntas")
        plt.tight_layout()
        plt.savefig(folder / f"comparacao_n{n}.png", dpi=160)
        plt.close()


def _plot_convergence(histories, instances=None):
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    folder = Path("results/figures")
    folder.mkdir(parents=True, exist_ok=True)

    target_instances = (
        sorted(set(instances))
        if instances is not None
        else sorted({h["instance_n"] for h in histories if "instance_n" in h})
    )

    for n in target_instances:
        plt.figure()
        has_curve = False

        for alg in ALGORITHMS:
            alg_runs = [
                h for h in histories
                if h.get("instance_n") == n and h.get("algorithm") == alg and h.get("history")
            ]
            if not alg_runs:
                continue

            # Calcula a melhor solução encontrada até cada avaliação (best-so-far) por execução
            best_so_far_curves = []
            max_eval = 0
            for item in alg_runs:
                points = sorted(item["history"], key=lambda p: p["evaluations"])
                best_val = float("inf")
                curve_map = {}
                for pt in points:
                    ev = int(pt["evaluations"])
                    c = float(pt["cost"])
                    if c < best_val:
                        best_val = c
                    curve_map[ev] = best_val
                    if ev > max_eval:
                        max_eval = ev
                best_so_far_curves.append(curve_map)

            if max_eval == 0 or not best_so_far_curves:
                continue

            eval_grid = np.arange(1, max_eval + 1)
            aligned_curves = []
            for curve_map in best_so_far_curves:
                vals = []
                current_best = float("inf")
                sorted_evs = sorted(curve_map.keys())
                ptr = 0
                for ev in eval_grid:
                    while ptr < len(sorted_evs) and sorted_evs[ptr] <= ev:
                        current_best = curve_map[sorted_evs[ptr]]
                        ptr += 1
                    # Se antes da primeira avaliação registrada ainda não há valor, usa o primeiro disponível
                    if current_best == float("inf") and sorted_evs:
                        current_best = curve_map[sorted_evs[0]]
                    vals.append(current_best)
                aligned_curves.append(vals)

            arr = np.array(aligned_curves, dtype=float)
            mean_curve = np.mean(arr, axis=0)
            std_curve = np.std(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean_curve)

            plt.plot(eval_grid, mean_curve, label=alg)
            plt.fill_between(eval_grid, mean_curve - std_curve, mean_curve + std_curve, alpha=0.18)
            has_curve = True

        if has_curve:
            plt.title(f"Convergência média (best-so-far) — N={n}")
            plt.xlabel("Avaliações da função objetivo")
            plt.ylabel("Menor custo médio acumulado")
            plt.legend()
            plt.tight_layout()
            plt.savefig(folder / f"convergencia_n{n}.png", dpi=160)
        plt.close()