import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import glob
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# ======================
# CONFIG
# ======================
st.set_page_config("Cyber Threat Detection", layout="wide")
st.title("🔐 Détection proactive et autoadaptive des cybermenaces")

BASE_PATH = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = f"{BASE_PATH}/data"
MODEL_BIN_PATH = f"{BASE_PATH}/ModelTuned"
MODEL_MULTI_PATH = f"{BASE_PATH}/ModelMulticlass"
DATASET_PATH = f"{BASE_PATH}/Dataset"

os.makedirs(DATA_PATH, exist_ok=True)

# ======================
# LOAD MODELS
# ======================
@st.cache_resource
def load_models():
    bin_model = joblib.load(f"{MODEL_BIN_PATH}/random_forest_FN22.pkl")
    bin_scaler = joblib.load(f"{MODEL_BIN_PATH}/Pscaler_FN22.pkl")
    multi_model = joblib.load(f"{MODEL_MULTI_PATH}/rf_multiclass_tuned_CICIDS2017.pkl")
    encoder = joblib.load(f"{MODEL_MULTI_PATH}/label_encoder_multiclass.pkl")
    return bin_model, bin_scaler, multi_model, encoder

binary_model, binary_scaler, multiclass_model, label_encoder = load_models()
st.success("✅ Modèles chargés")

# ======================
# UPLOAD INPUT
# ======================
st.header("📤 Charger le trafic réseau")
uploaded_file = st.file_uploader("Uploader input_traffic.csv", type="csv")

if uploaded_file is None:
    st.info("Veuillez uploader un fichier CSV")
    st.stop()

# Lire le fichier brut pour affichage, puis sélectionner les features attendues
df_raw = pd.read_csv(uploaded_file)
df_raw.columns = df_raw.columns.str.strip()

# Afficher le tableau des features (fichier uploadé)
with st.expander("Voir le tableau des features (fichier uploadé)", expanded=True):
    st.dataframe(df_raw, height=300)

# Conserver uniquement les colonnes attendues par le scaler/modèle
df_input = df_raw.loc[:, binary_scaler.feature_names_in_].copy()
df_input.replace([np.inf, -np.inf], np.nan, inplace=True)
df_input.dropna(inplace=True)



X_scaled = binary_scaler.transform(df_input)

# ======================
# PREDICTION
# ======================
THRESHOLD = st.slider("Seuil de confiance ATTACK", 0.5, 0.99, 0.7)

binary_pred = binary_model.predict(X_scaled)
binary_proba = binary_model.predict_proba(X_scaled)

results = []
new_attacks = []

for i in range(len(df_input)):
    conf = binary_proba[i][1]

    if binary_pred[i] == 1 and conf >= THRESHOLD:
        enc = multiclass_model.predict(df_input.iloc[i].values.reshape(1, -1))[0]
        attack_type = label_encoder.inverse_transform([enc])[0]
        status = "ATTACK"
        new_attacks.append(list(df_input.iloc[i]) + [1])
    else:
        status = "BENIGN"
        attack_type = "BENIGN"

    results.append({
        "Status": status,
        "Confidence": conf,
        "Attack_Type": attack_type
    })

df_results = pd.DataFrame(results)
df_output = pd.concat([df_input.reset_index(drop=True), df_results], axis=1)
df_output.to_csv(f"{DATA_PATH}/output_classification.csv", index=False)

# ======================
# DISPLAY RESULTS
# ======================
st.header("📊 Résultats")
st.dataframe(df_results)

# ======================
# GRAPHS
# ======================
st.subheader("📈 Visualisation")

col1, col2 = st.columns(2)

with col1:
    # Bar chart counts + pourcentages
    counts = df_results["Status"].value_counts()
    perc = counts / counts.sum() * 100
    colors_map = {"BENIGN": "#2ca02c", "ATTACK": "#d62728"}
    colors = [colors_map.get(k, "#1f77b4") for k in counts.index]

    # même hauteur que le donut (figsize height identique)
    fig, ax = plt.subplots(figsize=(6, 5))
    # fond noir
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    bars = ax.bar(counts.index, counts.values, color=colors)
    ax.set_title("Répartition BENIGN / ATTACK", color='white')
    ax.set_ylabel("Nombre de flux", color='white')
    ax.tick_params(colors='white')
    # annotations en blanc
    for rect, p in zip(bars, perc.values):
        height = rect.get_height()
        ax.annotate(f"{int(height)} ({p:.1f}%)", xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 6), textcoords="offset points", ha='center', va='bottom', color='white')
    st.pyplot(fig)

with col2:
    attack_counts = (
        df_results[df_results["Status"] == "ATTACK"]["Attack_Type"].value_counts()
    )

    if len(attack_counts) > 0:
        # même hauteur que le bar chart
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor('black')
        ax.set_facecolor('black')
        colors = plt.cm.tab20.colors
        wedges, texts, autotexts = ax.pie(
            attack_counts,
            labels=attack_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=colors,
            pctdistance=0.85,
            textprops={'color': 'white'}
        )
        # Donut centre matching background
        centre_circle = plt.Circle((0, 0), 0.70, fc='black')
        fig.gca().add_artist(centre_circle)
        # autotexts en blanc
        for t in autotexts:
            t.set_color('white')
        ax.set_title("🛑 Répartition des types d’attaques", fontsize=14, color='white')
        ax.axis("equal")
        st.pyplot(fig)
    else:
        st.info("Aucune attaque détectée pour afficher la répartition des types")

# Confiance: graphe simple (scatter + ligne) avec fond noir
fig, ax = plt.subplots(figsize=(12, 4))
fig.patch.set_facecolor('black')
ax.set_facecolor('black')

# X et couleurs par statut
x = np.arange(len(df_results))
color_map = {'BENIGN': '#2ca02c', 'ATTACK': '#d62728'}
point_colors = df_results['Status'].map(color_map).tolist()

# Ligne de confiance globale (léger fond blanc pour visibilité)
ax.plot(df_results['Confidence'].values, color='white', linewidth=0.8, alpha=0.5)
# Points colorés par statut
ax.scatter(x, df_results['Confidence'].values, c=point_colors, s=30, edgecolors='w')

# Seuil
ax.axhline(THRESHOLD, color='gray', linestyle='--', label='Seuil')

ax.set_title('📈 Niveau de confiance par flux', color='white')
ax.set_xlabel('Index du flux', color='white')
ax.set_ylabel('Confidence ATTACK', color='white')
ax.tick_params(colors='white')

# Légende
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
legend_elems = [Patch(facecolor=color_map['BENIGN'], label='BENIGN'),
               Patch(facecolor=color_map['ATTACK'], label='ATTACK'),
               Line2D([0], [0], color='gray', linestyle='--', label='Seuil')]
leg = ax.legend(handles=legend_elems)
if leg is not None:
    for txt in leg.get_texts():
        txt.set_color('white')
    try:
        leg.get_frame().set_facecolor('black')
        leg.get_frame().set_edgecolor('white')
    except Exception:
        pass

st.pyplot(fig)

# ======================
# AUTO-ADAPTATION
# ======================
st.header("♻️ Auto-adaptation")

if len(new_attacks) > 0:
    df_auto = pd.DataFrame(
        new_attacks,
        columns=list(binary_scaler.feature_names_in_) + ["Label"]
    )

    auto_file = f"{DATA_PATH}/auto_adapt_new_attacks.csv"
    if os.path.exists(auto_file):
        df_auto = pd.concat([pd.read_csv(auto_file), df_auto], ignore_index=True)

    df_auto.to_csv(auto_file, index=False)
    st.success(f"{len(new_attacks)} nouvelles attaques enregistrées")

# ======================
# AUTOMATIC RETRAIN
# ======================
# Vérifier si le fichier auto_adapt_new_attacks.csv existe et contient des lignes
import os
NEW_ATTACKS_FILE = f"{DATA_PATH}/auto_adapt_new_attacks.csv"
if os.path.exists(NEW_ATTACKS_FILE) and len(pd.read_csv(NEW_ATTACKS_FILE)) > 0:

    with st.spinner("Ré-entraînement automatique en cours..."):

        # Charger le dataset original
        dfs = [pd.read_csv(f) for f in glob.glob(f"{DATASET_PATH}/*.csv")]
        df_old = pd.concat(dfs, ignore_index=True)
        df_old.columns = df_old.columns.str.strip()
        df_old = df_old[df_old["Label"].isin(["BENIGN", "Attack", "ATTACK"])]
        df_old["Label"] = np.where(df_old["Label"] == "BENIGN", 0, 1)

        # Charger les nouvelles attaques
        df_new = pd.read_csv(NEW_ATTACKS_FILE)

        # Fusionner
        df_retrain = pd.concat([df_old, df_new], ignore_index=True)

        X = df_retrain[binary_scaler.feature_names_in_]
        y = df_retrain["Label"]

        # Nettoyage
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        X.dropna(inplace=True)
        y = y.loc[X.index]

        # Réentraîner scaler et modèle
        scaler_new = StandardScaler()
        X_scaled = scaler_new.fit_transform(X)

        model_new = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
        model_new.fit(X_scaled, y)

        # Sauvegarder le nouveau modèle
        joblib.dump(model_new, f"{MODEL_BIN_PATH}/random_forest_FN22.pkl")
        joblib.dump(scaler_new, f"{MODEL_BIN_PATH}/Pscaler_FN22.pkl")

    st.success("✅ Ré-entraînement terminé et modèle remplacé automatiquement")
    