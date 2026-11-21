from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def generate_eda(df: pd.DataFrame, target: str, output_dir: str | Path) -> None:
    """Gera tabelas e gráficos exploratórios sem assumir um domínio específico."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    features = [c for c in df.columns if c != target]
    numeric_features = df[features].select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [c for c in features if c not in numeric_features]

    df.isna().sum().rename("valores_ausentes").to_csv(out / "valores_ausentes.csv", encoding="utf-8-sig")
    df.dtypes.astype(str).rename("tipo").to_csv(out / "tipos_variaveis.csv", encoding="utf-8-sig")
    df.describe(include="all").transpose().to_csv(out / "estatisticas_descritivas.csv", encoding="utf-8-sig")
    df[target].value_counts(dropna=False).rename_axis(target).reset_index(name="quantidade").to_csv(
        out / "distribuicao_classes.csv", index=False, encoding="utf-8-sig"
    )

    profile = [
        f"Amostras: {len(df)}",
        f"Atributos preditivos: {len(features)}",
        f"Variável-alvo: {target}",
        f"Classes: {df[target].nunique(dropna=True)}",
        f"Registros duplicados (linha completa): {int(df.duplicated().sum())}",
        f"Valores ausentes totais: {int(df.isna().sum().sum())}",
        f"Atributos numéricos: {len(numeric_features)}",
        f"Atributos categóricos: {len(categorical_features)}",
        "",
        "A distribuição da variável-alvo foi salva em distribuicao_classes.csv.",
        "A EDA não remove duplicatas nem registros com atributos ausentes.",
        "Valores ausentes nos atributos serão imputados dentro dos pipelines de treino.",
        "Registros sem valor na variável-alvo são removidos antes da modelagem.",
    ]
    (out / "perfil_base.txt").write_text("\n".join(profile), encoding="utf-8")

    # Frequência de classes
    counts = df[target].astype(str).value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(max(7, min(14, 0.55 * len(counts))), 5))
    counts.plot(kind="bar", ax=ax)
    ax.set_title(f"Distribuição da variável-alvo: {target}")
    ax.set_xlabel("Classe")
    ax.set_ylabel("Quantidade de registros")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(out / "distribuicao_classes.png", dpi=160)
    plt.close(fig)

    # Histogramas dos atributos numéricos (até 12 para manter a saída legível).
    for feature in numeric_features[:12]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(pd.to_numeric(df[feature], errors="coerce").dropna(), bins=20, alpha=0.8)
        ax.set_title(f"Distribuição de {feature}")
        ax.set_xlabel(feature)
        ax.set_ylabel("Frequência")
        fig.tight_layout()
        fig.savefig(out / f"histograma_{_safe_name(feature)}.png", dpi=150)
        plt.close(fig)

    # Correlação entre atributos numéricos.
    if len(numeric_features) >= 2:
        selected = numeric_features[:25]
        corr = df[selected].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(max(7, 0.55 * len(selected)), max(6, 0.5 * len(selected))))
        image = ax.imshow(corr.values, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(selected)), selected, rotation=70, ha="right")
        ax.set_yticks(range(len(selected)), selected)
        ax.set_title("Correlação entre atributos numéricos")
        if len(selected) <= 12:
            for i in range(len(selected)):
                for j in range(len(selected)):
                    ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(image, ax=ax, label="Correlação")
        fig.tight_layout()
        fig.savefig(out / "correlacao_atributos.png", dpi=160)
        plt.close(fig)

    # Frequências das variáveis categóricas (até 8 colunas).
    for feature in categorical_features[:8]:
        counts = df[feature].astype("string").fillna("<ausente>").value_counts().head(20)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        counts.sort_values().plot(kind="barh", ax=ax)
        ax.set_title(f"Categorias mais frequentes: {feature}")
        ax.set_xlabel("Quantidade")
        ax.set_ylabel(feature)
        fig.tight_layout()
        fig.savefig(out / f"categorias_{_safe_name(feature)}.png", dpi=150)
        plt.close(fig)


def _safe_name(value: str) -> str:
    import re
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_")[:70] or "atributo"
