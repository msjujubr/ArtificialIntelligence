from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.supervised.data_loader import load_dataset, select_target_column
from src.supervised.models import build_model_searches, build_preprocessor
from src.supervised.train import _preprocess_frame

ROOT = Path(__file__).resolve().parents[1]


class TestGenericSupervisedSystem(unittest.TestCase):
    def test_load_original_uci_iris_data_without_header(self):
        df, metadata = load_dataset(ROOT / "data" / "iris.data")
        self.assertEqual(df.shape, (150, 5))
        self.assertEqual(metadata["cabecalho"], "ausente")
        self.assertEqual(df.iloc[0, -1], "Iris-setosa")

    def test_load_csv_with_header_and_semicolon(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.csv"
            path.write_text(
                "idade;cor;classe\n20;azul;A\n30;verde;B\n",
                encoding="utf-8",
            )
            df, metadata = load_dataset(path, header="present", separator=";")
            self.assertEqual(list(df.columns), ["idade", "cor", "classe"])
            self.assertEqual(df.shape, (2, 3))
            self.assertEqual(metadata["separador"], ";")

    def test_numeric_and_categorical_preprocessing_with_missing_values(self):
        df = pd.DataFrame({
            "idade": [20, 30, None, 40, 50, 60],
            "cor": ["azul", "verde", "azul", None, "vermelho", "verde"],
            "classe": ["A", "B", "A", "B", "A", "B"],
        })
        frame, features, _ = _preprocess_frame(df, "classe")
        X = frame[features]
        preprocessor, kinds = build_preprocessor(X)
        transformed = preprocessor.fit_transform(X)
        self.assertEqual(kinds["numericas"], ["idade"])
        self.assertEqual(kinds["categoricas"], ["cor"])
        self.assertEqual(transformed.shape[0], len(df))

    def test_numeric_categorical_override_is_one_hot_encoded(self):
        df = pd.DataFrame({
            "idade": [20, 30, 40, 50],
            "sexo_codificado": [0, 1, 0, 1],
        })
        preprocessor, kinds = build_preprocessor(df, categorical_override=["sexo_codificado"])
        transformed = preprocessor.fit_transform(df)
        self.assertEqual(kinds["numericas"], ["idade"])
        self.assertEqual(kinds["categoricas"], ["sexo_codificado"])
        self.assertEqual(transformed.shape[1], 3)

    def test_target_selection_accepts_one_based_index(self):
        df = pd.DataFrame({"x": [1, 2], "classe": ["A", "B"]})
        self.assertEqual(select_target_column(df, "2"), "classe")
        self.assertEqual(select_target_column(df, "classe"), "classe")

    def test_five_required_classifiers_are_available(self):
        X = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6]})
        searches = build_model_searches(X, max_k=3)
        self.assertEqual(
            set(searches),
            {"arvore_decisao", "knn", "svm", "random_forest", "adaboost"},
        )

    def test_target_missing_rows_and_all_empty_columns_are_handled(self):
        df = pd.DataFrame({
            "x": [1, 2, 3],
            "vazio": [None, None, None],
            "classe": ["A", None, "B"],
        })
        frame, features, meta = _preprocess_frame(df, "classe")
        self.assertEqual(len(frame), 2)
        self.assertEqual(features, ["x"])
        self.assertEqual(meta["linhas_sem_alvo_removidas"], 1)
        self.assertEqual(meta["atributos_totalmente_vazios_removidos"], ["vazio"])


if __name__ == "__main__":
    unittest.main()
