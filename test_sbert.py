
from sbert_matcher import SBERTRecipeMatcher

matcher = SBERTRecipeMatcher(
    csv_path="resep.csv",
    threshold=0.65,
)

bahan_pengguna = [
    "chicken",
    "potato",
    "carrot",
    "garlic",
]

hasil = matcher.recommend(
    user_ingredients=bahan_pengguna,
    top_k=5,
)

for nomor, resep in enumerate(hasil, start=1):
    print(f"\n{nomor}. {resep['title']}")
    print(f"Skor: {resep['score']:.4f}")
    print(f"Cakupan bahan: {resep['coverage']:.0%}")
    print(
        "Bahan cocok:",
        [
            item["recipe_ingredient"]
            for item in resep["matched_ingredients"]
        ],
    )
    print("Bahan lain:", resep["missing_ingredients"])
