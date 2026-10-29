
import ast
import json
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def parse_ingredient_list(value):
    """Mengubah isi kolom NER menjadi list bahan."""
    if isinstance(value, list):
        items = value
    elif pd.isna(value):
        return []
    else:
        value = str(value).strip()

        try:
            items = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            try:
                items = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                items = [value]

    if not isinstance(items, list):
        items = [items]

    return [
        normalize_ingredient(item)
        for item in items
        if isinstance(item, str) and normalize_ingredient(item)
    ]


def normalize_ingredient(value):
    """Normalisasi dasar tanpa mengubah makna bahan."""
    value = str(value).lower().strip()
    value = re.sub(r"\s+", " ", value)
    return value


class SBERTRecipeMatcher:
    def __init__(
        self,
        csv_path="resep.csv",
        model_name=MODEL_NAME,
        threshold=0.65,
    ):
        self.threshold = threshold
        self.model = SentenceTransformer(model_name)

        # Dataset menggunakan delimiter titik koma.
        # Dataset menggunakan delimiter titik koma dan encoding cp1252.
        self.recipes = pd.read_csv(
            csv_path,
            sep=";",
            encoding="cp1252"
        )

        required = {"title", "NER"}
        missing = required - set(self.recipes.columns)

        if missing:
            raise ValueError(
                f"Kolom dataset tidak ditemukan: {sorted(missing)}"
            )

        self.recipes = self.recipes.dropna(subset=["title"]).copy()
        self.recipes["parsed_ner"] = self.recipes["NER"].apply(
            parse_ingredient_list
        )

        self.recipes = self.recipes[
            self.recipes["parsed_ner"].map(len) > 3
        ].reset_index(drop=True)

        # Embed setiap nama bahan satu kali.
        all_ingredients = sorted({
            ingredient
            for ingredients in self.recipes["parsed_ner"]
            for ingredient in ingredients
        })

        self.ingredient_to_index = {
            ingredient: index
            for index, ingredient in enumerate(all_ingredients)
        }

        self.ingredient_embeddings = self.model.encode(
            all_ingredients,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        # Menyimpan indeks embedding untuk setiap resep.
        self.recipe_indices = [
            [
                self.ingredient_to_index[item]
                for item in ingredients
                if item in self.ingredient_to_index
            ]
            for ingredients in self.recipes["parsed_ner"]
        ]

    def recommend(self, user_ingredients, top_k=10):
        """
        Mengurutkan resep berdasarkan kecocokan semantik bahan.

        Skor:
        - similarity_mean: rata-rata similarity terbaik setiap
          bahan resep terhadap bahan milik pengguna.
        - coverage: proporsi bahan resep yang mencapai threshold.
        - score: gabungan kedua metrik.
        """
        user_ingredients = list(dict.fromkeys(
            normalize_ingredient(item)
            for item in user_ingredients
            if normalize_ingredient(item)
        ))

        if not user_ingredients:
            return []

        user_embeddings = self.model.encode(
            user_ingredients,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        results = []

        for row_index, recipe in self.recipes.iterrows():
            indices = self.recipe_indices[row_index]

            if not indices:
                continue

            recipe_embeddings = self.ingredient_embeddings[indices]

            # Baris = bahan resep, kolom = bahan pengguna.
            similarities = recipe_embeddings @ user_embeddings.T

            # Untuk setiap bahan resep, cari bahan pengguna
            # dengan similarity tertinggi.
            best_scores = similarities.max(axis=1)
            best_user_indices = similarities.argmax(axis=1)

            matched_mask = best_scores >= self.threshold
            coverage = float(matched_mask.mean())
            similarity_mean = float(best_scores.mean())

            # Skor awal gabungan, bukan probabilitas.
            score = 0.7 * coverage + 0.3 * similarity_mean

            matched = []
            missing = []

            for i, ingredient in enumerate(recipe["parsed_ner"]):
                if best_scores[i] >= self.threshold:
                    matched.append({
                        "recipe_ingredient": ingredient,
                        "user_ingredient": user_ingredients[
                            best_user_indices[i]
                        ],
                        "similarity": round(
                            float(best_scores[i]), 4
                        ),
                    })
                else:
                    missing.append(ingredient)

            result = {
                "title": recipe["title"],
                "score": round(score, 4),
                "coverage": round(coverage, 4),
                "similarity_mean": round(similarity_mean, 4),
                "matched_ingredients": matched,
                "missing_ingredients": missing,
            }

            # Tambahkan instruksi dan tautan bila tersedia.
            if "directions" in self.recipes.columns:
                result["directions"] = recipe["directions"]

            if "link" in self.recipes.columns:
                result["link"] = recipe["link"]

            results.append(result)

        results.sort(
            key=lambda item: (
                item["score"],
                item["coverage"],
                item["similarity_mean"],
            ),
            reverse=True,
        )

        return results[:top_k]
