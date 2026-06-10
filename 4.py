import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv('covid_data_not_null.csv')
new_cases = df['new_cases']

df['high_cases'] = (df['new_cases'] > 50).astype(int)

X = df[['total_cases', 'total_deaths', 'population']]
y = df['high_cases']

print(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y)

model = RandomForestClassifier(n_estimators=100)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)


acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)


print(acc)
print(f1)
print(recall)
print(precision)


matrix = confusion_matrix(y_test, y_pred)


sns.heatmap(matrix)
plt.show()