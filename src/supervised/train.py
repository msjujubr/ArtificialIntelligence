from __future__ import annotations

import json
import platform
import re
import warnings
from pathlib import Path
from typing import Sequence

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.tree import plot_tree, export_text, DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

from .eda import generate_eda
from .models import build_model_searches

SCORING = "f1_macro"
MODEL_LABELS = {
    "arvore_decisao": "Árvore de Decisão",
    "knn": "KNN",
    "svm": "SVM",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
}


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", str(value)).strip("_")[:70] or "coluna"


def _preprocess_frame(
    df: pd.DataFrame,
    target: str,
    drop_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, object]]:
    """Prepara apenas estrutura/valores; parâmetros estatísticos são aprendidos no Pipeline."""
    if target not in df.columns:
        raise ValueError(f"A variável-alvo '{target}' não existe na base.")

    frame = df.copy()
    requested_drop = list(drop_columns or [])
    unknown_drop = [c for c in requested_drop if c not in frame.columns]
    if unknown_drop:
        raise ValueError(f"Colunas indicadas em --drop-cols não encontradas: {unknown_drop}")
    if target in requested_drop:
        raise ValueError("A variável-alvo não pode ser removida em --drop-cols.")
    if requested_drop:
        frame = frame.drop(columns=requested_drop)

    before_target = len(frame)
    frame = frame.dropna(subset=[target]).copy()
    removed_target_missing = before_target - len(frame)
    frame[target] = frame[target].astype(str).str.strip()
    frame = frame[frame[target].ne("")].copy()

    feature_columns = [c for c in frame.columns if c != target]
    all_missing = [c for c in feature_columns if frame[c].isna().all()]
    if all_missing:
        frame = frame.drop(columns=all_missing)
        feature_columns = [c for c in frame.columns if c != target]

    if not feature_columns:
        raise ValueError("Nenhum atributo preditivo restou. Verifique a seleção da variável-alvo.")
    if frame[target].nunique() < 2:
        raise ValueError("A variável-alvo precisa conter pelo menos duas classes distintas.")

    metadata = {
        "linhas_sem_alvo_removidas": int(removed_target_missing),
        "atributos_totalmente_vazios_removidos": all_missing,
        "colunas_excluidas_pelo_usuario": requested_drop,
    }
    return frame, feature_columns, metadata


def _check_stratification(y: pd.Series, test_size: float) -> None:
    counts = y.value_counts()
    classes = len(counts)
    if counts.min() < 2:
        rare = counts[counts < 2].to_dict()
        raise ValueError(
            "Não é possível fazer divisão estratificada: cada classe precisa ter pelo menos "
            f"duas amostras. Classes com menos de duas ocorrências: {rare}"
        )
    n_test = int(np.ceil(len(y) * test_size)) if isinstance(test_size, float) else int(test_size)
    n_train = len(y) - n_test
    if n_test < classes or n_train < classes:
        raise ValueError(
            f"A divisão treino/teste produziria {n_test} amostras de teste e {n_train} de treino "
            f"para {classes} classes. Ajuste --test-size ou utilize uma base maior."
        )


def _save_confusion_matrix(y_true, y_pred, model_name: str, labels: list[str], tables_dir: Path, figures_dir: Path):
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        tables_dir / f"matriz_confusao_{model_name}.csv", encoding="utf-8-sig"
    )
    # Uma matriz gráfica com centenas de classes é pouco legível; o CSV completo permanece disponível.
    if len(labels) > 30:
        return
    fig, ax = plt.subplots(figsize=(max(6, min(12, 0.45 * len(labels))), max(5, min(10, 0.4 * len(labels)))))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d", xticks_rotation=45
    )
    ax.set_title(f"Matriz de confusão — {MODEL_LABELS[model_name]}")
    fig.tight_layout()
    fig.savefig(figures_dir / f"matriz_confusao_{model_name}.png", dpi=160)
    plt.close(fig)


def _get_transformed_feature_names(pipeline) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    try:
        return [str(x) for x in preprocessor.get_feature_names_out()]
    except Exception:
        estimator = pipeline.named_steps["model"]
        count = int(getattr(estimator, "n_features_in_", 0))
        return [f"atributo_transformado_{i}" for i in range(1, count + 1)]


def _export_interpretable_models(model, name: str, figures_dir: Path, tables_dir: Path, classes: list[str]):
    estimator = model.named_steps["model"]
    feature_names = _get_transformed_feature_names(model)

    if isinstance(estimator, DecisionTreeClassifier):
        fig, ax = plt.subplots(figsize=(18, 10))
        plot_tree(
            estimator,
            feature_names=feature_names,
            class_names=classes,
            filled=True,
            rounded=True,
            proportion=True,
            fontsize=7,
            max_depth=4,
            ax=ax,
        )
        ax.set_title("Árvore de decisão selecionada (visualização limitada a 4 níveis)")
        fig.tight_layout()
        fig.savefig(figures_dir / "arvore_decisao_otima.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        rules = export_text(estimator, feature_names=feature_names, decimals=3, max_depth=6)
        (tables_dir / "regras_arvore_decisao.txt").write_text(rules, encoding="utf-8")

    if isinstance(estimator, (DecisionTreeClassifier, RandomForestClassifier, AdaBoostClassifier)):
        if not hasattr(estimator, "feature_importances_"):
            return
        importances = pd.Series(estimator.feature_importances_, index=feature_names).sort_values(ascending=False)
        importances.rename("importancia").to_csv(
            tables_dir / f"importancia_atributos_{name}.csv", encoding="utf-8-sig"
        )
        top = importances.head(25).sort_values()
        fig, ax = plt.subplots(figsize=(9, max(5, 0.28 * len(top))))
        top.plot(kind="barh", ax=ax)
        ax.set_title(f"Importância dos atributos — {MODEL_LABELS[name]}")
        ax.set_xlabel("Importância")
        ax.set_ylabel("Atributo após pré-processamento")
        fig.tight_layout()
        fig.savefig(figures_dir / f"importancia_atributos_{name}.png", dpi=160)
        plt.close(fig)


def run_experiments(
    df: pd.DataFrame,
    target: str,
    dataset_metadata: dict[str, object] | None = None,
    output_dir: str | Path | None = None,
    drop_columns: Sequence[str] | None = None,
    test_size: float = 0.20,
    random_state: int = 42,
    requested_cv_folds: int = 5,
    n_jobs: int = 1,
    categorical_columns: Sequence[str] | None = None,
) -> dict[str, object]:
    """Executa EDA, validação cruzada e avaliação final dos cinco classificadores."""
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("--test-size deve estar entre 0.05 e 0.50.")
    if requested_cv_folds < 2:
        raise ValueError("--cv-folds precisa ser pelo menos 2.")

    frame, feature_columns, preparation_metadata = _preprocess_frame(df, target, drop_columns)
    y = frame[target]
    X = frame[feature_columns]
    _check_stratification(y, test_size)

    output = Path(output_dir) if output_dir else Path("results") / "dataset"
    output = output.resolve()
    eda_dir = output / "eda"
    tables_dir = output / "tables"
    figures_dir = output / "figures"
    models_dir = output / "models"
    for folder in (eda_dir, tables_dir, figures_dir, models_dir):
        folder.mkdir(parents=True, exist_ok=True)

    generate_eda(frame, target, eda_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    min_train_class = int(y_train.value_counts().min())
    n_splits = min(requested_cv_folds, min_train_class)
    if n_splits < 2:
        raise ValueError(
            "Há poucas amostras de alguma classe no treino para validação cruzada estratificada. "
            "Aumente a base ou ajuste --test-size."
        )
    if n_splits != requested_cv_folds:
        print(
            f"[Aviso] CV ajustada de {requested_cv_folds} para {n_splits} folds, "
            "pois a classe menos frequente tem poucas amostras no treino."
        )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    max_k = max(1, int(np.floor(len(y_train) * (n_splits - 1) / n_splits)))
    categorical_columns = list(categorical_columns or [])
    unknown_categorical = [c for c in categorical_columns if c not in X_train.columns]
    if unknown_categorical:
        raise ValueError(f"Colunas categóricas não encontradas entre os atributos: {unknown_categorical}")
    searches = build_model_searches(
        X_train,
        random_state=random_state,
        max_k=max_k,
        categorical_override=categorical_columns,
    )

    labels = sorted(y.astype(str).unique().tolist())
    cv_summaries: list[dict[str, object]] = []
    test_metrics: list[dict[str, object]] = []
    fitted_models = {}
    convergence_warnings: list[str] = []

    for name, (estimator, param_grid) in searches.items():
        print(f"\n[Ajustando] {MODEL_LABELS[name]} ...")
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring=SCORING,
            cv=cv,
            refit=True,
            n_jobs=n_jobs,
            return_train_score=False,
            error_score="raise",
        )
        with warnings.catch_warnings(record=True) as captured_warnings:
            warnings.simplefilter("always")
            search.fit(X_train, y_train)
        for warning_item in captured_warnings:
            if issubclass(warning_item.category, ConvergenceWarning):
                convergence_warnings.append(
                    f"{MODEL_LABELS[name]}: {warning_item.message}"
                )
        best_model = search.best_estimator_
        y_pred = best_model.predict(X_test)

        cv_summaries.append({
            "modelo": MODEL_LABELS[name],
            "f1_macro_cv_media": float(search.best_score_),
            "f1_macro_cv_desvio": float(search.cv_results_["std_test_score"][search.best_index_]),
            "melhores_parametros": json.dumps(search.best_params_, default=str, ensure_ascii=False),
        })
        metrics = {
            "modelo": MODEL_LABELS[name],
            "acuracia": float(accuracy_score(y_test, y_pred)),
            "precisao_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
            "revocacao_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        }
        test_metrics.append(metrics)

        report = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
        pd.DataFrame(report).transpose().to_csv(
            tables_dir / f"relatorio_classificacao_{name}.csv", encoding="utf-8-sig"
        )
        _save_confusion_matrix(y_test, y_pred, name, labels, tables_dir, figures_dir)

        cv_frame = pd.DataFrame(search.cv_results_).sort_values("rank_test_score", ascending=True)
        useful_cols = [
            c for c in cv_frame.columns
            if c.startswith("param_") or c.startswith("split")
            or c in {"mean_test_score", "std_test_score", "mean_train_score", "rank_test_score"}
        ]
        cv_frame[useful_cols].to_csv(
            tables_dir / f"cv_resultados_{name}.csv", index=False, encoding="utf-8-sig"
        )

        joblib.dump(best_model, models_dir / f"{name}.joblib")
        fitted_models[name] = best_model
        _export_interpretable_models(best_model, name, figures_dir, tables_dir, labels)
        print(f"  Melhor F1 macro CV: {search.best_score_:.4f}")
        print(f"  F1 macro teste: {metrics['f1_macro']:.4f}")
        print(f"  Melhores parâmetros: {search.best_params_}")

    cv_df = pd.DataFrame(cv_summaries).sort_values("f1_macro_cv_media", ascending=False)
    test_df = pd.DataFrame(test_metrics).sort_values("f1_macro", ascending=False)
    cv_df.to_csv(tables_dir / "cv_resumo.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(tables_dir / "metricas_teste.csv", index=False, encoding="utf-8-sig")

    # Escolha do modelo somente pela validação cruzada do conjunto de treino.
    winner_label = str(cv_df.iloc[0]["modelo"])
    winner_name = next(k for k, v in MODEL_LABELS.items() if v == winner_label)
    joblib.dump(fitted_models[winner_name], models_dir / "melhor_modelo.joblib")
    winner_metadata = {
        "modelo": winner_name,
        "nome": winner_label,
        "variavel_alvo": target,
        "atributos_entrada": feature_columns,
        "classes": labels,
    }
    (models_dir / "melhor_modelo.json").write_text(
        json.dumps(winner_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (models_dir / "melhor_modelo.txt").write_text(
        f"Modelo selecionado exclusivamente pela validação cruzada no treino: {winner_label}\n"
        f"F1 macro médio CV: {cv_df.iloc[0]['f1_macro_cv_media']:.6f}\n",
        encoding="utf-8",
    )

    # Gráfico comparativo das métricas calculadas somente no teste reservado.
    metrics_to_plot = ["acuracia", "precisao_macro", "revocacao_macro", "f1_macro"]
    comparison = test_df.melt(id_vars="modelo", value_vars=metrics_to_plot, var_name="metrica", value_name="valor")
    fig, ax = plt.subplots(figsize=(11, 6))
    for metric in metrics_to_plot:
        block = comparison[comparison["metrica"] == metric]
        ax.plot(block["modelo"], block["valor"], marker="o", label=metric)
    ax.set_ylim(0, 1.05)
    ax.set_title("Comparação dos classificadores no conjunto de teste")
    ax.set_xlabel("Modelo")
    ax.set_ylabel("Pontuação")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "comparacao_modelos_teste.png", dpi=160)
    plt.close(fig)

    if convergence_warnings:
        (tables_dir / "avisos_convergencia.txt").write_text(
            "\n".join(convergence_warnings), encoding="utf-8"
        )

    metadata = {
        **(dataset_metadata or {}),
        **preparation_metadata,
        "nome_variavel_alvo": target,
        "atributos_preditivos": feature_columns,
        "atributos_numericos": X.select_dtypes(include=["number", "bool"]).columns.tolist(),
        "atributos_categoricos": sorted(set(
            [c for c in feature_columns if c not in X.select_dtypes(include=["number", "bool"]).columns]
            + categorical_columns
        )),
        "atributos_categoricos_forcados": categorical_columns,
        "n_registros_duplicados": int(frame.duplicated().sum()),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "random_state": random_state,
        "test_size": test_size,
        "cv": f"StratifiedKFold(n_splits={n_splits}, shuffle=True, random_state={random_state})",
        "scoring": SCORING,
        "n_total": int(len(frame)),
        "n_treino": int(len(X_train)),
        "n_teste": int(len(X_test)),
        "classes": labels,
        "classes_treino": y_train.value_counts().to_dict(),
        "classes_teste": y_test.value_counts().to_dict(),
        "modelo_selecionado_por_cv": winner_label,
        "avisos_convergencia": convergence_warnings,
    }
    (output / "protocolo_experimental.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    print("\n=== Resumo da validação cruzada (treino) ===")
    print(cv_df.to_string(index=False))
    print("\n=== Métricas finais (teste reservado) ===")
    print(test_df.to_string(index=False))
    print(f"\nModelo escolhido pela CV: {winner_label}")
    print(f"Resultados gravados em: {output}")
    return {"cv": cv_df, "test": test_df, "winner": winner_label, "output_dir": output}
