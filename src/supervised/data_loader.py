from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".data"}
MISSING_TOKENS = ["?", "NA", "N/A", "null", "None", "nan"]


def find_datasets(data_dir: str | Path) -> list[Path]:
    """Lista arquivos CSV/DATA diretamente dentro da pasta data/."""
    folder = Path(data_dir)
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def resolve_dataset_path(value: str | Path, data_dir: str | Path) -> Path:
    """Resolve caminho informado, priorizando a pasta data/ para nomes simples."""
    path = Path(value).expanduser()
    if path.exists():
        return path.resolve()
    candidate = Path(data_dir) / path
    if candidate.exists():
        return candidate.resolve()
    raise FileNotFoundError(
        f"Arquivo '{value}' não encontrado. Coloque um .csv ou .data em '{Path(data_dir)}'."
    )


def _detect_separator(path: Path) -> str:
    sample = path.read_text(encoding="utf-8-sig", errors="replace")[:8192]
    sample_lines = [line for line in sample.splitlines() if line.strip()]
    sample = "\n".join(sample_lines[:15])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        first = sample_lines[0] if sample_lines else ""
        if "," in first:
            return ","
        if ";" in first:
            return ";"
        if "\t" in first:
            return "\t"
        return r"\s+"


def _resolve_header(header: str, path: Path) -> int | None:
    normalized = header.lower()
    if normalized == "present":
        return 0
    if normalized == "absent":
        return None
    if normalized != "auto":
        raise ValueError("header deve ser 'auto', 'present' ou 'absent'.")
    # Convenção prática: .data costuma ser distribuído sem cabeçalho; .csv costuma tê-lo.
    # O usuário pode sobrescrever esta heurística com --header.
    return None if path.suffix.lower() == ".data" else 0


def _unique_column_names(columns: Iterable[object]) -> list[str]:
    counts: dict[str, int] = {}
    result: list[str] = []
    for index, value in enumerate(columns, start=1):
        name = str(value).strip() or f"coluna_{index}"
        if name in counts:
            counts[name] += 1
            name = f"{name}_{counts[name]}"
        else:
            counts[name] = 1
        result.append(name)
    return result


def load_dataset(
    path: str | Path,
    header: str = "auto",
    separator: str = "auto",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Lê .csv ou .data e retorna (DataFrame, metadados de leitura).

    Não tenta adivinhar a variável-alvo. A escolha do alvo é feita pelo usuário
    após a exibição das colunas, pois essa informação depende do problema estudado.
    """
    data_path = Path(path).expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Base de dados não encontrada: {data_path}")
    if data_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("Formato não suportado. Utilize arquivos .csv ou .data.")

    sep = _detect_separator(data_path) if separator == "auto" else separator
    if sep == "whitespace":
        sep = r"\s+"
    header_value = _resolve_header(header, data_path)

    read_kwargs = {
        "sep": sep,
        "header": header_value,
        "skipinitialspace": True,
        "skip_blank_lines": True,
        "na_values": MISSING_TOKENS,
        "keep_default_na": True,
        "encoding": "utf-8-sig",
        "engine": "python",
    }
    try:
        df = pd.read_csv(data_path, **read_kwargs)
    except UnicodeDecodeError:
        read_kwargs["encoding"] = "latin-1"
        df = pd.read_csv(data_path, **read_kwargs)

    if df.empty:
        raise ValueError("O arquivo foi lido, mas não contém registros.")

    if header_value is None:
        df.columns = [f"atributo_{i}" for i in range(1, len(df.columns) + 1)]
    else:
        df.columns = _unique_column_names(df.columns)

    # Remove linhas completamente vazias, não linhas parcialmente incompletas.
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise ValueError("A base não possui registros válidos.")

    # Valores infinitos passam a ser ausentes para permitir imputação dentro do Pipeline.
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols):
        df.loc[:, numeric_cols] = df.loc[:, numeric_cols].replace([np.inf, -np.inf], np.nan)

    metadata = {
        "arquivo": str(data_path),
        "extensao": data_path.suffix.lower(),
        "separador": "espaço em branco" if sep == r"\s+" else ("TAB" if sep == "\t" else sep),
        "cabecalho": "presente" if header_value == 0 else "ausente",
        "linhas": int(df.shape[0]),
        "colunas": int(df.shape[1]),
    }
    return df, metadata


def select_target_column(df: pd.DataFrame, requested: str | None = None) -> str:
    """Resolve coluna-alvo por nome ou índice 1-based; pergunta interativamente se faltar."""
    columns = [str(c) for c in df.columns]
    if requested is not None:
        value = str(requested).strip()
        if value.isdigit():
            index = int(value)
            if 1 <= index <= len(columns):
                return columns[index - 1]
            raise ValueError(f"Índice de alvo inválido: {index}. Escolha de 1 a {len(columns)}.")
        if value in columns:
            return value
        raise ValueError(f"Coluna-alvo '{value}' não existe. Colunas disponíveis: {columns}")

    print("\nColunas disponíveis:")
    for i, column in enumerate(columns, start=1):
        print(f"  {i:>2}. {column} ({df[column].dtype})")
    while True:
        try:
            choice = input("Informe o número ou o nome da coluna que representa a classe (alvo): ").strip()
        except EOFError as exc:
            raise ValueError(
                "A variável-alvo precisa ser informada. Execute no terminal ou utilize --target NOME_DA_COLUNA."
            ) from exc
        try:
            return select_target_column(df, choice)
        except ValueError as exc:
            print(f"Entrada inválida: {exc}")
