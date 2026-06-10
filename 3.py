import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


df = pd.read_csv('covid_data_not_null.csv')
new_cases = df['new_cases']

df['high_cases'] = (df['new_cases'] > 1000).astype(int)

X = df[['total_cases', 'total_deaths', 'population']]
y = df['high_cases']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(acc)
print(f1)