from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class TreeNode:
    low: int
    high: int
    threshold: int | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None
    value: int | None = None

    @property
    def is_leaf(self) -> bool:
        return self.value is not None


class NumberGuessingProblem:
    """Árvore binária de comparações que identifica cada inteiro de 1 a n.

    Cromossomo: N-1 valores em [0,1], em pré-ordem.
    O gene é convertido em um limiar válido para o intervalo do nó.
    """

    def __init__(self, n: int):
        if n < 2:
            raise ValueError("A instância deve ter N >= 2.")
        self.n = n
        self.dimension = n - 1

    @staticmethod
    def _clamp_gene(value: float) -> float:
        return min(1.0, max(0.0, float(value)))

    def decode(self, chromosome: List[float]) -> TreeNode:
        if len(chromosome) != self.dimension:
            raise ValueError(f"Esperados {self.dimension} genes.")
        cursor = 0

        def build(low: int, high: int) -> TreeNode:
            nonlocal cursor
            if low == high:
                return TreeNode(low, high, value=low)
            gene = self._clamp_gene(chromosome[cursor])
            cursor += 1
            # Existem (high-low) limiares possíveis: low..high-1.
            choices = high - low
            offset = min(choices - 1, int(gene * choices))
            threshold = low + offset
            node = TreeNode(low, high, threshold=threshold)
            node.left = build(low, threshold)
            node.right = build(threshold + 1, high)
            return node

        return build(1, self.n)

    def ask(self, root: TreeNode, number: int) -> tuple[int, int]:
        """Retorna (valor identificado, quantidade de perguntas)."""
        if not 1 <= number <= self.n:
            raise ValueError("Número fora do intervalo da instância.")
        node, questions = root, 0
        while not node.is_leaf:
            questions += 1
            node = node.left if number <= node.threshold else node.right
        return node.value, questions

    def evaluate(self, chromosome: List[float]) -> Dict[str, Any]:
        root = self.decode(chromosome)
        depths = []
        correct = True
        for number in range(1, self.n + 1):
            identified, questions = self.ask(root, number)
            correct &= identified == number
            depths.append(questions)
        return {
            "cost": sum(depths) / self.n,
            "average_questions": sum(depths) / self.n,
            "max_questions": max(depths),
            "min_questions": min(depths),
            "identified": sum(depths) * 0 + self.n if correct else 0,
            "feasible": correct,
            "nodes": 2 * self.n - 1,
            "depths": depths,
        }

    def random_solution(self, rng) -> List[float]:
        return [rng.random() for _ in range(self.dimension)]

    def balanced_solution(self) -> List[float]:
        """Constrói genes que escolhem sempre o ponto médio do intervalo."""
        genes = []
        def visit(low, high):
            if low == high:
                return
            mid = (low + high) // 2
            choices = high - low
            genes.append((mid - low + 0.25) / choices)
            visit(low, mid)
            visit(mid + 1, high)
        visit(1, self.n)
        return genes

    def tree_as_dict(self, chromosome: List[float]) -> dict:
        def convert(node):
            if node.is_leaf:
                return {"answer": node.value}
            return {
                "question": f"número <= {node.threshold}?",
                "yes": convert(node.left),
                "no": convert(node.right),
            }
        return convert(self.decode(chromosome))
