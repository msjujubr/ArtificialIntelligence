from __future__ import annotations

import argparse
from pathlib import Path

from src.supervised.data_loader import find_datasets, load_dataset, resolve_dataset_path, select_target_column
from src.supervised.train import run_experiments

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sistema genérico de classificação supervisionada — Parte I do Projeto 22."
    )
    parser.add_argument("--file", help="Nome/caminho do dataset .csv ou .data; omitindo, lista data/.")
    parser.add_argument("--target", help="Coluna-alvo (nome ou índice começando em 1).")
    parser.add_argument(
        "--header", choices=["auto", "present", "absent"], default="auto",
        help="Cabeçalho: auto (padrão .csv presente/.data ausente), present ou absent.",
    )
    parser.add_argument(
        "--separator", choices=["auto", "comma", "semicolon", "tab", "pipe", "whitespace"],
        default="auto", help="Separador dos campos.",
    )
    parser.add_argument("--drop-cols", default="", help="Colunas a ignorar, separadas por vírgula (nomes exatos).")
    parser.add_argument(
        "--categorical-cols", default="",
        help="Força colunas a serem tratadas como categóricas (nomes separados por vírgula), inclusive se forem numéricas.",
    )
    parser.add_argument("--test-size", type=float, default=0.20, help="Proporção de teste (padrão: 0.20).")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória (padrão: 42).")
    parser.add_argument("--cv-folds", type=int, default=5, help="Número desejado de folds (padrão: 5).")
    parser.add_argument("--jobs", type=int, default=1, help="Processos paralelos do GridSearchCV (padrão: 1).")
    parser.add_argument("--output", help="Pasta de saída. Padrão: results/<nome-do-dataset>/.")
    return parser.parse_args()


def _separator_argument(value: str) -> str:
    return {
        "auto": "auto",
        "comma": ",",
        "semicolon": ";",
        "tab": "\t",
        "pipe": "|",
        "whitespace": "whitespace",
    }[value]


def choose_dataset(requested: str | None) -> Path:
    datasets = find_datasets(DATA_DIR)
    if requested:
        return resolve_dataset_path(requested, DATA_DIR)
    if not datasets:
        raise FileNotFoundError(
            f"Nenhum arquivo .csv ou .data foi encontrado em {DATA_DIR}. "
            "Adicione uma base de dados e execute novamente."
        )
    if len(datasets) == 1:
        print(f"Dataset encontrado: {datasets[0].name}")
        return datasets[0]
    print("\nDatasets encontrados em data/:")
    for index, path in enumerate(datasets, start=1):
        print(f"  {index}. {path.name}")
    while True:
        try:
            option = input("Escolha o número do dataset: ").strip()
        except EOFError as exc:
            raise ValueError(
                "Há mais de um dataset em data/. Informe qual deseja usar com --file NOME_DO_ARQUIVO."
            ) from exc
        if option.isdigit() and 1 <= int(option) <= len(datasets):
            return datasets[int(option) - 1]
        print("Opção inválida. Tente novamente.")


def main() -> int:
    args = parse_args()
    dataset_path = choose_dataset(args.file)
    df, read_metadata = load_dataset(
        dataset_path,
        header=args.header,
        separator=_separator_argument(args.separator),
    )

    print("\n=== Dataset carregado ===")
    print(f"Arquivo: {dataset_path}")
    print(f"Linhas: {len(df)} | Colunas: {len(df.columns)}")
    print(f"Cabeçalho: {read_metadata['cabecalho']} | Separador: {read_metadata['separador']}")
    print("\nPrévia:")
    print(df.head(5).to_string(index=False))

    target = select_target_column(df, args.target)
    print(f"\nVariável-alvo selecionada: {target}")
    drop_columns = [c.strip() for c in args.drop_cols.split(",") if c.strip()]
    categorical_columns = [c.strip() for c in args.categorical_cols.split(",") if c.strip()]

    output_dir = Path(args.output) if args.output else ROOT / "results" / dataset_path.stem
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    run_experiments(
        df=df,
        target=target,
        dataset_metadata=read_metadata,
        output_dir=output_dir,
        drop_columns=drop_columns,
        test_size=args.test_size,
        random_state=args.seed,
        requested_cv_folds=args.cv_folds,
        n_jobs=args.jobs,
        categorical_columns=categorical_columns,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
