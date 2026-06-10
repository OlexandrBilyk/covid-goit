import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

df = pd.read_csv('covid_data_not_null.csv')

df['total_deaths'] = df['total_deaths'].fillna(df['total_deaths'].median())
df['population'] = df['population'].fillna(df['population'].median())

df.to_csv('covid_data_not_null.csv')

X = df[['total_cases', 'new_deaths', 'population']]
y = df['total_deaths']

train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.3)

model = LinearRegression()

model.fit(train_X, train_y)

y_pred = model.predict(test_X)


mse = mean_squared_error(test_y, y_pred)
r2 = r2_score(test_y, y_pred)

print(mse)
print(r2)

print('---------------------------------------------------')

plt.scatter(test_y, y_pred)
plt.xlabel('Актуальні')
plt.ylabel('Передбачувальні')
plt.show()

diff = test_y - y_pred

plt.hist(diff, bins=5)
plt.show()