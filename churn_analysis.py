import pandas as pd

df = pd.read_csv('Customer Churn.csv')
print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df['Churn'].value_counts())
df.columns = df.columns.str.strip()
print('Missing values:', df.isnull().sum().sum())
print('Duplicate rows:', df.duplicated().sum())
clean_df = df.drop_duplicates().copy()
print('Cleaned shape:', clean_df.shape)
print('Remaining duplicates:', clean_df.duplicated().sum())
print(clean_df['Churn'].value_counts())
import matplotlib.pyplot as plt

clean_df['Churn'].value_counts().sort_index().plot(kind='bar', color=['green', 'orange'])
plt.xticks([0, 1], ['Stayed', 'Churned'], rotation=0)
plt.title('Customer Churn Distribution')
plt.ylabel('Customers')
plt.tight_layout()
plt.savefig('churn_distribution.png')
plt.show()
complaint_rate = clean_df.groupby('Complains')['Churn'].mean() * 100
print(complaint_rate)

complaint_rate.plot(kind='bar', color=['steelblue', 'tomato'])
plt.xticks([0, 1], ['No complaint', 'Complaint'], rotation=0)
plt.ylabel('Churn rate (%)')
plt.title('Churn Rate by Complaint Status')
plt.tight_layout()
plt.savefig('churn_by_complaints.png')
plt.show()
plan_rate = clean_df.groupby('Tariff Plan')['Churn'].mean() * 100
print(plan_rate)

plan_rate.plot(kind='bar', color=['skyblue', 'purple'])
plt.xticks([0, 1], ['Pay as you go', 'Contractual'], rotation=0)
plt.ylabel('Churn rate (%)')
plt.title('Churn Rate by Tariff Plan')
plt.tight_layout()
plt.savefig('churn_by_plan.png')
plt.show()
X = clean_df.drop(columns=['Churn'])
y = clean_df['Churn']

print('Features:', X.shape)
print('Target:', y.shape)
print('Repeated feature rows:', X.duplicated().sum())
from sklearn.model_selection import StratifiedGroupKFold

groups = pd.util.hash_pandas_object(X, index=False)
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print('Train:', X_train.shape)
print('Test:', X_test.shape)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print('Model trained successfully')
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier

baseline = DummyClassifier(strategy='most_frequent')
baseline.fit(X_train, y_train)
print('Baseline accuracy:', baseline.score(X_test, y_test))
print('Model accuracy:', accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))
print(confusion_matrix(y_test, y_pred))
balanced_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, class_weight='balanced')
)
balanced_model.fit(X_train, y_train)
balanced_pred = balanced_model.predict(X_test)
print(classification_report(y_test, balanced_pred, zero_division=0))
print(confusion_matrix(y_test, balanced_pred))
from sklearn.metrics import ConfusionMatrixDisplay

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=axes[0], colorbar=False)
axes[0].set_title('Original Model')
ConfusionMatrixDisplay.from_predictions(y_test, balanced_pred, ax=axes[1], colorbar=False)
axes[1].set_title('Balanced Model')
plt.tight_layout()
plt.savefig('confusion_matrix_comparison.png')
plt.show()
from sklearn.metrics import precision_score, recall_score, f1_score

results = pd.DataFrame([
    {'Model': name, 'Accuracy': accuracy_score(y_test, pred),
     'Precision': precision_score(y_test, pred, zero_division=0),
     'Recall': recall_score(y_test, pred, zero_division=0),
     'F1': f1_score(y_test, pred, zero_division=0)}
    for name, pred in [('Original', y_pred), ('Balanced', balanced_pred)]
])
results.to_csv('model_results.csv', index=False)
print(results)