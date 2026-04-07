# ============================================================
#   CROP YIELD PREDICTION - Using Real Dataset
#   Simple Linear Regression - Easy to understand
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder
import sys

# ── Save all printed output to a file AND show on screen ──
class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()

sys.stdout = Logger("crop_output.txt")

print("=" * 55)
print("   CROP YIELD PREDICTION - Real Dataset")
print("=" * 55)


# ============================================================
# STEP 1: LOAD DATASET
# ============================================================

print("\n--- STEP 1: Loading Dataset ---")

df = pd.read_csv('Crop_data.csv')
df.columns = ['Crop', 'State', 'Cost_A2FL', 'Cost_C2', 'Cost_Production', 'Yield']

print(f"Total records : {len(df)} rows")
print(f"Total columns : {len(df.columns)}")
print("\nFirst 5 rows:")
print(df.head().to_string())
print("\nMissing values:", df.isnull().sum().sum(), "(none - data is clean!)")


# ============================================================
# STEP 2: UNDERSTAND THE DATA
# ============================================================

print("\n--- STEP 2: Data Summary ---")
print(f"\n{'Crop':<25} {'Records':>8} {'Avg Yield (Q/Ha)':>18}")
print("-" * 54)
for crop in sorted(df['Crop'].unique()):
    count = len(df[df['Crop'] == crop])
    avg   = df[df['Crop'] == crop]['Yield'].mean()
    print(f"{crop:<25} {count:>8} {avg:>18.2f}")

print(f"\nLowest  yield : {df['Yield'].min():.2f} Q/Ha  --> {df.loc[df['Yield'].idxmin(),'Crop']}")
print(f"Highest yield : {df['Yield'].max():.2f} Q/Ha  --> {df.loc[df['Yield'].idxmax(),'Crop']}")
print(f"Average yield : {df['Yield'].mean():.2f} Q/Ha")


# ============================================================
# STEP 3: ENCODE WORDS TO NUMBERS
# ============================================================

print("\n--- STEP 3: Encoding Crops and States ---")

crop_encoder  = LabelEncoder()
state_encoder = LabelEncoder()
df['Crop_num']  = crop_encoder.fit_transform(df['Crop'])
df['State_num'] = state_encoder.fit_transform(df['State'])

print("\nCrop encoding:")
for i, name in enumerate(crop_encoder.classes_):
    print(f"  {name:<25} -> {i}")

print("\nState encoding:")
for i, name in enumerate(state_encoder.classes_):
    print(f"  {name:<20} -> {i}")


# ============================================================
# STEP 4: SPLIT DATA
# ============================================================

print("\n--- STEP 4: Splitting Data (80% train / 20% test) ---")

X = df[['Crop_num', 'State_num', 'Cost_A2FL', 'Cost_C2', 'Cost_Production']]
y = df['Yield']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training rows : {len(X_train)}  (model learns from these)")
print(f"Testing rows  : {len(X_test)}   (used to check accuracy)")


# ============================================================
# STEP 5: TRAIN MODEL
# ============================================================

print("\n--- STEP 5: Training Linear Regression Model ---")

model = LinearRegression()
model.fit(X_train, y_train)

print("Training complete!")
print("\nCoefficients (what the model learned):")
features = ['Crop', 'State', 'Cost_A2FL', 'Cost_C2', 'Cost_Production']
for name, coef in zip(features, model.coef_):
    print(f"  {name:<20} = {coef:+.4f}")
print(f"  {'Intercept':<20} = {model.intercept_:.4f}")


# ============================================================
# STEP 6: TEST AND SHOW PREDICTIONS
# ============================================================

print("\n--- STEP 6: Test Results (Actual vs Predicted) ---")

predictions = model.predict(X_test)

print(f"\n{'#':<4} {'Crop':<25} {'State':<20} {'Actual':>10} {'Predicted':>10} {'Diff':>10}")
print("=" * 82)
for i, (actual, pred) in enumerate(zip(y_test, predictions)):
    crop_name  = df.loc[X_test.index[i], 'Crop']
    state_name = df.loc[X_test.index[i], 'State']
    diff = actual - pred
    flag = "  <-- close!" if abs(diff) < 50 else ""
    print(f"{i+1:<4} {crop_name:<25} {state_name:<20} {actual:>10.2f} {pred:>10.2f} {diff:>+10.2f}{flag}")


# ============================================================
# STEP 7: ACCURACY
# ============================================================

print("\n--- STEP 7: Model Accuracy ---")

r2   = r2_score(y_test, predictions)
mse  = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)

print(f"\nR2 Score  : {r2:.4f}  ({r2*100:.1f}% of yield variation explained)")
print(f"RMSE      : {rmse:.2f} Quintal/Ha (average prediction error)")

if r2 >= 0.9:
    verdict = "Excellent model!"
elif r2 >= 0.75:
    verdict = "Good model - decent accuracy"
elif r2 >= 0.5:
    verdict = "Fair model - acceptable for small dataset"
else:
    verdict = "Weak model - needs more data"
print(f"Verdict   : {verdict}")


# ============================================================
# STEP 8: PREDICT FOR ALL 49 RECORDS (full dataset)
# ============================================================

print("\n--- STEP 8: Predicted Yield for ALL 49 Records ---")
print("(This shows what the model predicts for every row in your dataset)\n")

all_preds = model.predict(X)

print(f"{'#':<4} {'Crop':<25} {'State':<20} {'Actual':>10} {'Predicted':>10} {'Diff':>10}")
print("=" * 82)
for i in range(len(df)):
    crop_name  = df.iloc[i]['Crop']
    state_name = df.iloc[i]['State']
    actual     = df.iloc[i]['Yield']
    pred       = all_preds[i]
    diff       = actual - pred
    print(f"{i+1:<4} {crop_name:<25} {state_name:<20} {actual:>10.2f} {pred:>10.2f} {diff:>+10.2f}")

print(f"\nOverall R2 on full data : {r2_score(y, all_preds):.4f}")


# ============================================================
# STEP 9: NEW PREDICTIONS
# ============================================================

print("\n--- STEP 9: New Crop Predictions ---")
print("(Predicting yield for new inputs not in the dataset)\n")

new_cases = [
    ('PADDY',     'Punjab',         25000, 45000, 700),
    ('WHEAT',     'Uttar Pradesh',  19000, 32000, 770),
    ('SUGARCANE', 'Maharashtra',    57000, 85000, 108),
    ('MAIZE',     'Karnataka',      14000, 21000, 580),
    ('COTTON',    'Gujarat',        29000, 42000, 2180),
    ('GRAM',      'Rajasthan',       9000, 13000, 1700),
    ('GROUNDNUT', 'Tamil Nadu',     22000, 30000, 2400),
    ('MOONG',     'Andhra Pradesh',  7000, 13000, 2200),
]

print(f"{'#':<4} {'Crop':<25} {'State':<20} {'Cost A2FL':>10} {'Predicted Yield':>16}")
print("=" * 78)
for idx, (crop, state, cost_a2fl, cost_c2, cost_prod) in enumerate(new_cases):
    crop_num  = crop_encoder.transform([crop])[0]
    state_num = state_encoder.transform([state])[0]
    new_input = pd.DataFrame(
        [[crop_num, state_num, cost_a2fl, cost_c2, cost_prod]],
        columns=['Crop_num', 'State_num', 'Cost_A2FL', 'Cost_C2', 'Cost_Production']
    )
    result = model.predict(new_input)[0]
    print(f"{idx+1:<4} {crop:<25} {state:<20} {cost_a2fl:>10,} {result:>12.2f} Q/Ha")

print("\n" + "=" * 55)
print("   OUTPUT SAVED TO: crop_output.txt")
print("   CHARTS  SAVED TO: crop_results.png")
print("=" * 55)


# ============================================================
# STEP 10: DRAW AND SAVE CHARTS
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Crop Yield Prediction - Linear Regression (Real Dataset)', fontsize=13)

# Chart 1: Actual vs Predicted (test set)
axes[0].scatter(y_test, predictions, color='steelblue', s=80, zorder=5, edgecolors='white')
lims = [min(y_test.min(), predictions.min()) - 10,
        max(y_test.max(), predictions.max()) + 10]
axes[0].plot(lims, lims, 'r--', linewidth=1.5, label='Perfect prediction')
axes[0].set_xlabel('Actual Yield (Q/Ha)')
axes[0].set_ylabel('Predicted Yield (Q/Ha)')
axes[0].set_title(f'Actual vs Predicted\n(R2 = {r2:.3f})')
axes[0].legend(fontsize=9)
for i, (actual, pred) in enumerate(zip(y_test, predictions)):
    crop_name = df.loc[X_test.index[i], 'Crop']
    axes[0].annotate(crop_name[:5], (actual, pred),
                     textcoords='offset points', xytext=(4, 4),
                     fontsize=7, color='gray')

# Chart 2: Average Yield by Crop
crop_avg = df.groupby('Crop')['Yield'].mean().sort_values(ascending=True)
colors   = plt.cm.Set2(np.linspace(0, 1, len(crop_avg)))
bars = axes[1].barh(crop_avg.index, crop_avg.values, color=colors, edgecolor='white')
axes[1].set_xlabel('Average Yield (Q/Ha)')
axes[1].set_title('Average Yield by Crop')
for bar, val in zip(bars, crop_avg.values):
    axes[1].text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                 f'{val:.1f}', va='center', fontsize=8)
axes[1].set_xlim(0, crop_avg.max() + 150)

# Chart 3: Cost vs Yield
crop_colors = {crop: plt.cm.tab10(i) for i, crop in enumerate(df['Crop'].unique())}
for crop in df['Crop'].unique():
    subset = df[df['Crop'] == crop]
    axes[2].scatter(subset['Cost_A2FL'], subset['Yield'],
                    label=crop, color=crop_colors[crop], s=55, edgecolors='white')
axes[2].set_xlabel('Cultivation Cost A2+FL (Rs/Ha)')
axes[2].set_ylabel('Yield (Q/Ha)')
axes[2].set_title('Cultivation Cost vs Yield')
axes[2].legend(fontsize=7, loc='upper left')

plt.tight_layout()
plt.savefig('crop_results.png', dpi=150, bbox_inches='tight')
plt.close()

