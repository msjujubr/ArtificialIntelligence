from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier


def build_preprocessor(X, categorical_override=None):
    """Cria pré-processamento automático de dados numéricos e categóricos.

    Imputação e codificação ficam dentro do Pipeline, portanto são ajustadas
    somente nos dados de treino de cada fold, evitando vazamento de dados.
    """
    numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    # Algumas bases armazenam categorias como códigos numéricos (ex.: 1, 2, 3).
    # O usuário pode forçar essas colunas para One-Hot Encoding.
    forced_categorical = list(categorical_override or [])
    unknown = [c for c in forced_categorical if c not in X.columns]
    if unknown:
        raise ValueError(f"Colunas categóricas não encontradas: {unknown}")
    for column in forced_categorical:
        if column in numeric_features:
            numeric_features.remove(column)
        if column not in categorical_features:
            categorical_features.append(column)

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ])
        transformers.append(("numericas", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categoricas", categorical_pipeline, categorical_features))

    if not transformers:
        raise ValueError("Não há atributos preditivos utilizáveis após selecionar o alvo.")

    return ColumnTransformer(transformers=transformers, remainder="drop"), {
        "numericas": numeric_features,
        "categoricas": categorical_features,
    }


def build_model_searches(X, random_state: int = 42, max_k: int = 15, categorical_override=None):
    """Retorna os cinco modelos obrigatórios e suas grades de hiperparâmetros."""
    tree_preprocessor, _ = build_preprocessor(X, categorical_override=categorical_override)
    knn_preprocessor, _ = build_preprocessor(X, categorical_override=categorical_override)
    svm_preprocessor, _ = build_preprocessor(X, categorical_override=categorical_override)
    forest_preprocessor, _ = build_preprocessor(X, categorical_override=categorical_override)
    boost_preprocessor, _ = build_preprocessor(X, categorical_override=categorical_override)

    tree = Pipeline([
        ("preprocessor", tree_preprocessor),
        ("model", DecisionTreeClassifier(random_state=random_state)),
    ])
    tree_grid = {
        "model__criterion": ["gini", "entropy"],
        "model__max_depth": [None, 5],
        "model__min_samples_leaf": [1, 2],
    }

    knn = Pipeline([
        ("preprocessor", knn_preprocessor),
        ("scaler", "passthrough"),
        ("model", KNeighborsClassifier()),
    ])
    if max_k >= 7:
        k_values = [3, 5, 7]
    elif max_k >= 5:
        k_values = [1, 3, 5]
    elif max_k >= 3:
        k_values = [1, 2, 3]
    else:
        k_values = [1]
    knn_grid = {
        "scaler": [StandardScaler(with_mean=False), "passthrough"],
        "model__n_neighbors": k_values,
        "model__weights": ["uniform"],
        "model__p": [1, 2],
    }

    svm = Pipeline([
        ("preprocessor", svm_preprocessor),
        ("scaler", "passthrough"),
        # Limite explícito para que uma configuração sem escalonamento e mal
        # condicionada não mantenha a busca em execução por tempo indefinido.
        ("model", SVC(max_iter=10000, tol=1e-3)),
    ])
    svm_grid = [
        {
            "scaler": [StandardScaler(with_mean=False), "passthrough"],
            "model__kernel": ["linear"],
            "model__C": [0.1, 1],
        },
        {
            "scaler": [StandardScaler(with_mean=False), "passthrough"],
            "model__kernel": ["rbf"],
            "model__C": [0.1, 1],
            "model__gamma": ["scale"],
        },
    ]

    forest = Pipeline([
        ("preprocessor", forest_preprocessor),
        ("model", RandomForestClassifier(random_state=random_state, n_jobs=1)),
    ])
    forest_grid = {
        "model__n_estimators": [50, 100],
        "model__max_depth": [None, 10],
        "model__min_samples_leaf": [1, 2],
    }

    boost = Pipeline([
        ("preprocessor", boost_preprocessor),
        ("model", AdaBoostClassifier(random_state=random_state)),
    ])
    # Quatro combinações já permitem investigar os dois parâmetros obrigatórios,
    # mantendo o custo de execução mais previsível para datasets maiores.
    boost_grid = {
        "model__n_estimators": [50, 100],
        "model__learning_rate": [0.1, 1.0],
    }

    return {
        "arvore_decisao": (tree, tree_grid),
        "knn": (knn, knn_grid),
        "svm": (svm, svm_grid),
        "random_forest": (forest, forest_grid),
        "adaboost": (boost, boost_grid),
    }
