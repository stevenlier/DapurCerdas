import ast
import json
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

DEFAULT_THRESHOLD = 0.85


def normalize_ingredient(value):
    """Normalisasi dasar tanpa mengubah makna bahan."""
    value = str(value).lower().strip()
    value = re.sub(r"\s+", " ", value)
    return value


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


class SBERTRecipeMatcher:
    def __init__(
        self,
        csv_path="resep.csv",
        model_name=MODEL_NAME,
        threshold=DEFAULT_THRESHOLD,
    ):
        self.threshold = float(threshold)

        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Threshold harus berada pada rentang 0 sampai 1.")

        self.model = SentenceTransformer(model_name)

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

        # Embed setiap nama bahan NER satu kali.
        all_ingredients = sorted({
            ingredient
            for ingredients in self.recipes["parsed_ner"]
            for ingredient in ingredients
        })

        self.ingredient_to_index = {
            ingredient: index
            for index, ingredient in enumerate(all_ingredients)
        }

        self.all_ingredients = all_ingredients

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

        # Menyimpan informasi input terakhir yang lolos threshold.
        self.last_filtered_user_ingredients = []
        self.last_rejected_user_ingredients = []

    def filter_user_ingredients(self, user_ingredients):
        """
        Menyaring bahan input pengguna secara global.

        Bahan pengguna hanya dipertahankan jika memiliki setidaknya
        satu pasangan bahan NER dataset dengan similarity >= threshold.
        Bahan yang tidak memiliki pasangan semantik yang memenuhi
        threshold tidak digunakan dalam pencarian rekomendasi.
        """
        normalized = list(dict.fromkeys(
            normalize_ingredient(item)
            for item in user_ingredients
            if normalize_ingredient(item)
        ))

        if not normalized or len(self.ingredient_embeddings) == 0:
            return [], normalized

        user_embeddings = self.model.encode(
            normalized,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        # Baris = bahan NER dataset, kolom = bahan input pengguna.
        similarities = self.ingredient_embeddings @ user_embeddings.T

        # Skor terbaik untuk setiap bahan input pengguna,
        # dibandingkan dengan seluruh bahan NER dataset.
        best_scores_per_user_ingredient = similarities.max(axis=0)

        keep_mask = best_scores_per_user_ingredient >= self.threshold

        filtered = [
            ingredient
            for ingredient, keep in zip(normalized, keep_mask)
            if bool(keep)
        ]

        rejected = [
            ingredient
            for ingredient, keep in zip(normalized, keep_mask)
            if not bool(keep)
        ]

        return filtered, rejected

    def recommend(self, user_ingredients, top_k=10):
        """
        Rekomendasi resep dengan threshold semantik 0.85 (default).

        Alur:
        1. Seluruh bahan input dinormalisasi.
        2. Input yang tidak punya pasangan semantik >= threshold
           pada seluruh NER dataset dikeluarkan dari input rekomendasi.
        3. Setiap bahan NER resep dibandingkan hanya dengan input
           yang lolos penyaringan global.
        4. Pasangan bahan dengan similarity < threshold tidak masuk
           matched_ingredients dan tidak berkontribusi pada skor.
        5. Coverage = jumlah bahan NER resep yang cocok / seluruh
           bahan NER resep.
        6. Bahan NER asli tetap dipertahankan di parsed_ner.
        """
        filtered_user_ingredients, rejected_user_ingredients = (
            self.filter_user_ingredients(user_ingredients)
        )

        self.last_filtered_user_ingredients = filtered_user_ingredients
        self.last_rejected_user_ingredients = rejected_user_ingredients

        if not filtered_user_ingredients:
            return []

        user_embeddings = self.model.encode(
            filtered_user_ingredients,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        results = []

        for row_index, recipe in self.recipes.iterrows():
            indices = self.recipe_indices[row_index]

            if not indices:
                continue

            recipe_embeddings = self.ingredient_embeddings[indices]

            # Baris = bahan NER resep, kolom = input yang lolos filter.
            similarities = recipe_embeddings @ user_embeddings.T

            best_scores = similarities.max(axis=1)
            best_user_indices = similarities.argmax(axis=1)

            # Threshold diterapkan per pasangan bahan resep-input.
            matched_mask = best_scores >= self.threshold

            total_ner_ingredients = len(indices)
            matched_count = int(matched_mask.sum())

            # Resep tanpa satu pun bahan cocok tidak direkomendasikan.
            if matched_count == 0:
                continue

            matched = []
            missing = []
            matched_scores = []

            for i, ingredient in enumerate(recipe["parsed_ner"]):
                similarity = float(best_scores[i])

                if similarity >= self.threshold:
                    matched_scores.append(similarity)

                    matched.append({
                        "recipe_ingredient": ingredient,
                        "user_ingredient": filtered_user_ingredients[
                            best_user_indices[i]
                        ],
                        "similarity": round(similarity, 4),
                    })
                else:
                    # Bahan ini tetap ada pada NER asli, tetapi tidak
                    # menjadi bahan cocok dan tidak dipakai dalam skor.
                    missing.append(ingredient)

            # Coverage yang benar: bahan NER lolos / seluruh bahan NER.
            coverage = matched_count / total_ner_ingredients

            # Rata-rata hanya dari pasangan yang lolos threshold.
            similarity_mean = float(np.mean(matched_scores))

            # Skor gabungan hanya menggunakan hasil yang lolos.
            score = 0.7 * coverage + 0.3 * similarity_mean

            result = {
                "title": recipe["title"],
                "score": round(float(score), 4),
                "coverage": round(float(coverage), 4),
                "similarity_mean": round(similarity_mean, 4),
                "ner_ingredient_count": total_ner_ingredients,
                "matched_ingredient_count": matched_count,
                "matched_ingredients": matched,
                "missing_ingredients": missing,
                "recommendation_input_ingredients": filtered_user_ingredients.copy(),
                "rejected_user_ingredients": rejected_user_ingredients.copy(),
            }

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
