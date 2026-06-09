import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, confusion_matrix
import seaborn as sns

# ---- Load data ----
df = pd.read_csv('grid_data_scaled.csv')

features = ['voltage_pu', 'load_mw', 'solar_mw', 'net_power', 'is_prosumer']
X = df[features].values
y = df['label'].values

# ---- Train/test split 70/30 ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


models = {
    'KNN':                  KNeighborsClassifier(n_neighbors=5),
    'SVM':                  SVC(kernel='rbf', C=1.0, random_state=42),
    'Logistic Regression':  LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':        RandomForestClassifier(n_estimators=100, random_state=42),
    'ANN':                  MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}

# ---- Train, predict, evaluate ----
results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    results[name] = {
        'Accuracy': round(acc * 100, 2),
        'F1 Score': round(f1, 4),
        'MAE':      round(mae, 4),
        'RMSE':     round(rmse, 4),
        'y_pred':   y_pred
    }

    print(f"{name:22s} | Accuracy: {acc*100:.2f}% | F1: {f1:.4f} | MAE: {mae:.4f} | RMSE: {rmse:.4f}")

# ---- Print comparison table (screenshot this) ----
print("\n===== MODEL COMPARISON TABLE =====")
print(f"{'Model':<22} {'Accuracy':>10} {'F1 Score':>10} {'MAE':>8} {'RMSE':>8}")
print("-" * 62)
for name, r in results.items():
    print(
        f"{name:<22} {r['Accuracy']:>9}% {r['F1 Score']:>10} {r['MAE']:>8} {r['RMSE']:>8}")

# ---- Find best model ----
best = max(results, key=lambda k: results[k]['Accuracy'])
print(f"\nBest model: {best} with {results[best]['Accuracy']}% accuracy")

# ---- Graph 2: Accuracy bar chart ----
names = list(results.keys())
accs = [results[n]['Accuracy'] for n in names]

plt.figure(figsize=(9, 4))
bars = plt.bar(names, accs, color=[
               '#4472C4', '#ED7D31', '#A9D18E', '#FF6B6B', '#7B68EE'])
plt.ylabel('Accuracy (%)')
plt.title('ML Model Accuracy Comparison')
plt.ylim(0, 110)
for bar, acc in zip(bars, accs):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{acc}%', ha='center', fontsize=9)
plt.tight_layout()
plt.savefig('graph2_accuracy.png', dpi=120)
plt.show()

# ---- Graph 3: Confusion matrix of best model ----
cm = confusion_matrix(y_test, results[best]['y_pred'])
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Deficit', 'Surplus'],
            yticklabels=['Deficit', 'Surplus'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title(f'Confusion Matrix — {best}')
plt.tight_layout()
plt.savefig('graph3_confusion.png', dpi=120)
plt.show()

# ---- Save trading decisions (used in file 3) ----
best_model = models[best]
df_full = pd.read_csv('grid_data_scaled.csv')
df_full['predicted'] = best_model.predict(df_full[features].values)
df_full.to_csv('trading_data.csv', index=False)

print("\nDone. Saved: graph2_accuracy.png, graph3_confusion.png, trading_data.csv")
