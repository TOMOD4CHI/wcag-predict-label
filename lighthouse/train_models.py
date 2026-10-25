
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# =====================================
# 1. Charger le dataset
# =====================================

df = pd.read_csv("dataset_lighthouse.csv")

print("Nombre de lignes :", len(df))
print("Colonnes :", df.columns.tolist())

# Supprimer les lignes sans score
df = df.dropna(subset=["score_lighthouse"]).copy()

# =====================================
# 2. Créer les classes à prédire
# =====================================

# 0 : accessibilité faible (0-49)
# 1 : accessibilité moyenne (50-89)
# 2 : accessibilité élevée (90-100)

def classify_score(score):
    if score < 50:
        return 0
    elif score < 90:
        return 1
    else:
        return 2

df["accessibility_class"] = df["score_lighthouse"].apply(classify_score)

print("\nDistribution des classes :")
print(df["accessibility_class"].value_counts().sort_index())

# =====================================
# 3. Préparer X et y
# =====================================

# Exclure les informations non numériques
# et les colonnes cibles
excluded = [
    "url",
    "score_lighthouse",
    "scan_date",
    "lighthouse_version",
    "accessibility_class"
]

X = df.drop(columns=excluded, errors="ignore")

X = X.apply(pd.to_numeric, errors="coerce")

# Supprimer les colonnes entièrement vides
X = X.dropna(axis=1, how="all")

y = df["accessibility_class"]

if X.empty:
    raise ValueError("Aucune feature numérique disponible.")

if len(df) < 10:
    raise ValueError("Dataset trop petit pour cette expérience.")

# =====================================
# 4. Division train / validation
# =====================================

# Stratification si chaque classe possède
# suffisamment d'exemples
counts = y.value_counts()

stratify = y if (
    len(counts) > 1
    and counts.min() >= 2
    and int(np.ceil(len(y) * 0.2)) >= len(counts)
    and int(np.floor(len(y) * 0.8)) >= len(counts)
) else None

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=stratify
)

# Remplacer les valeurs manquantes
imputer = SimpleImputer(strategy="constant", fill_value=-1)

X_train = imputer.fit_transform(X_train)
X_val = imputer.transform(X_val)

print("\nTaille entraînement :", len(X_train))
print("Taille validation :", len(X_val))

if y_train.nunique() < 2:
    raise ValueError(
        "Le jeu d'entraînement doit contenir au moins 2 classes."
    )

# XGBoost attend des classes consécutives
# 0, 1, ... même si une classe est absente.
classes = sorted(y_train.unique())
class_mapping = {
    old_class: index
    for index, old_class in enumerate(classes)
}

y_train_encoded = y_train.map(class_mapping)

# =====================================
# 5. Définir les trois modèles
# =====================================

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        objective=(
            "multi:softprob"
            if len(classes) > 2
            else "binary:logistic"
        ),
        eval_metric=(
            "mlogloss"
            if len(classes) > 2
            else "logloss"
        ),
        random_state=42
    ),

    "LightGBM": LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        num_leaves=7,
        min_child_samples=5,
        verbosity=-1,
        random_state=42
    )
}

# =====================================
# 6. Entraîner et évaluer
# =====================================

results = []

for name, model in models.items():

    print("\n" + "=" * 45)
    print("Modèle :", name)
    print("=" * 45)

    model.fit(X_train, y_train_encoded)

    predictions_encoded = model.predict(X_val)

    # Revenir aux classes originales
    predictions = np.array(classes)[
        np.asarray(predictions_encoded, dtype=int)
    ]

    accuracy = accuracy_score(y_val, predictions)

    f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    print(f"Accuracy : {accuracy:.4f}")
    print(f"F1-score macro : {f1:.4f}")

    print("\nRapport de classification :")
    print(
        classification_report(
            y_val,
            predictions,
            zero_division=0
        )
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "F1_macro": f1
    })

# =====================================
# 7. Comparaison des modèles
# =====================================

results_df = pd.DataFrame(results)

print("\n===== COMPARAISON =====")
print(results_df.to_string(index=False))

results_df.to_csv(
    "model_results.csv",
    index=False
)

best_model = results_df.loc[
    results_df["F1_macro"].idxmax()
]

print("\nMeilleur modèle selon F1 macro :")
print(best_model["Model"])
print("F1 :", round(best_model["F1_macro"], 4))
