import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os

# Directory for saving plots
os.makedirs('plots', exist_ok=True)

# Set style for visuals
plt.style.use('default')
sns.set_palette("husl")

# Loading, cleaning, formatting data
df = pd.read_csv("spotify_songs.csv")

df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

for col in ["track_popularity", "popularity_score", "popularity"]:
    if col in df.columns:
        pop_col = col
        break
else:
    raise ValueError("Popularity column not found.")

pop = df[pop_col].astype(float)
df["popularity_numeric"] = pop * 100 if pop.max() <= 1 else pop

def to_label(x):
    if x >= 70: return "high"
    if x >= 40: return "medium"
    return "low"

df["popularity_label"] = df["popularity_numeric"].apply(to_label)

print("\nLabel distribution:")
print(df["popularity_label"].value_counts())

# Visualize popularity distribution
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.hist(df["popularity_numeric"], bins=30, edgecolor='black', alpha=0.7)
plt.xlabel('Popularity Score')
plt.ylabel('Frequency')
plt.title('Distribution of Popularity Scores')

plt.subplot(1, 2, 2)
df["popularity_label"].value_counts().plot(kind='bar', color=['skyblue', 'lightcoral', 'lightgreen'])
plt.xlabel('Popularity Category')
plt.ylabel('Count')
plt.title('Distribution of Popularity Categories')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('plots/popularity_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# Select usable numeric audio features
audio_features = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "liveness", "valence", "tempo",
    "key", "mode"
]
audio_features = [c for c in audio_features if c in df.columns]

# Ensure numeric casting
for c in audio_features:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Drop rows missing required fields
df_clean = df.dropna(subset=audio_features + ["popularity_label"])

print(f"\nRows before cleaning: {len(df)}")
print(f"Rows after cleaning: {len(df_clean)}")

# One-hot encode playlist_genre
if "playlist_genre" in df_clean.columns:
    df_encoded = pd.get_dummies(df_clean, columns=["playlist_genre"], drop_first=True)
else:
    df_encoded = df_clean

# Final feature list
genre_cols = [c for c in df_encoded.columns if c.startswith("playlist_genre_")]
X_cols = audio_features + genre_cols

print("\nFinal feature columns used:")
print(X_cols)

# Build features and labels
X = df_encoded[X_cols]
y = df_encoded["popularity_label"]

print(f"\nFinal X shape: {X.shape}")
print("Target distribution:")
print(y.value_counts())

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {acc:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix Visualization
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=sorted(y.unique()), 
            yticklabels=sorted(y.unique()))
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Popularity Prediction')
plt.savefig('plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# Feature importance
feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)

# Feature Importance Visualization
plt.figure(figsize=(10, 8))
top_features = feat_imp.head(15)
colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
top_features.plot(kind='barh', color=colors)
plt.xlabel('Feature Importance')
plt.title('Top 15 Most Important Features for Predicting Song Popularity')
plt.tight_layout()
plt.savefig('plots/feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nTop 15 most important features:")
print(top_features)

# Identify misclassified samples
results = df_encoded.loc[X_test.index].copy()
results["true"] = y_test
results["pred"] = y_pred
miss = results[results["true"] != results["pred"]]

print(f"\nTotal misclassified samples: {len(miss)}")
print(f"Accuracy: {acc:.2%}")

# Detailed misclassification analysis
name_cols = [c for c in ["track_name", "track_artist", "artist_name"] if c in miss.columns]
display_cols = name_cols + ["popularity_numeric", "true", "pred"] + audio_features[:3]  # Include first 3 audio features

misclassified_analysis = miss[display_cols].copy()

print("\nFirst 5 misclassified songs with features:")
for idx, row in misclassified_analysis.head(5).iterrows():
    print(f"\n--- Misclassified Song #{list(misclassified_analysis.head(5).index).index(idx)+1} ---")
    if 'track_name' in row:
        print(f"Song: {row['track_name']}")
    if 'track_artist' in row:
        print(f"Artist: {row['track_artist']}")
    print(f"True Popularity: {row['true']} ({row['popularity_numeric']:.1f})")
    print(f"Predicted: {row['pred']}")
    if 'danceability' in row:
        print(f"Danceability: {row['danceability']:.3f}")
    if 'energy' in row:
        print(f"Energy: {row['energy']:.3f}")
    if 'valence' in row:
        print(f"Valence: {row['valence']:.3f}")

# Additional visualization: Feature distributions by popularity category
plt.figure(figsize=(15, 10))

# Plot top 4 most important features
top_4_features = feat_imp.head(4).index.tolist()

for i, feature in enumerate(top_4_features[:4]):
    plt.subplot(2, 2, i+1)
    for popularity_class in sorted(df_clean["popularity_label"].unique()):
        subset = df_clean[df_clean["popularity_label"] == popularity_class]
        plt.hist(subset[feature], alpha=0.6, label=popularity_class, bins=20)
    plt.xlabel(feature)
    plt.ylabel('Frequency')
    plt.title(f'Distribution of {feature} by Popularity')
    plt.legend()

plt.tight_layout()
plt.savefig('plots/feature_distributions_by_popularity.png', dpi=300, bbox_inches='tight')
plt.close()

# Final summary
print("\n" + "="*50)
print("ANALYSIS SUMMARY")
print("="*50)
print(f"Dataset size: {len(df_clean)} songs")
print(f"Features used: {len(X_cols)}")
print(f"Final model accuracy: {acc:.2%}")
print(f"Misclassified songs: {len(miss)} out of {len(X_test)}")
print("\nMost predictive features:")
for i, (feat, imp) in enumerate(feat_imp.head(5).items(), 1):
    print(f"  {i}. {feat}: {imp:.4f}")