import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

df = pd.read_csv('covid_data.csv')

# print(df.head())
# print(df.info())
# print(df.columns)


df = df.drop(['excess_mortality_cumulative_absolute', 'excess_mortality_cumulative', 'excess_mortality', 'excess_mortality_cumulative_per_million'], axis=1)


# print(df.isnull().sum())

df['new_cases'] = df['new_cases'].fillna(df['new_cases'].median())
df['new_deaths'] = df['new_deaths'].fillna(df['new_deaths'].median())
df['total_cases'] = df['total_cases'].fillna(df['total_cases'].median())
df['gdp_per_capita'] = df['gdp_per_capita'].fillna(df['gdp_per_capita'].median())

df.to_csv('covid_data_not_null.csv')

# print(df[['new_cases', 'new_deaths', 'total_cases']].isnull().sum())

# corr = df[['new_cases', 'new_deaths', 'total_cases', 'population', 'gdp_per_capita']].corr()

# sns.heatmap(corr)
# plt.show()

# plt.hist(df['total_cases'], bins=7, color='red')
# plt.show()
# plt.hist(df['total_deaths'], bins=7, color='purple')
# plt.show()


# sns.boxplot(data=df, x='continent', y='total_deaths_per_million')
# plt.show()




countries = df.groupby('location')['total_vaccinations'].max().nlargest(5).index

df_f = df[df['location'].isin(countries)].copy()

df_f['date'] = pd.to_datetime(df_f['date'])

fig = px.line(
    df_f, 
    x='date', 
    y='total_vaccinations', 
    color='location',
)

fig.update_layout(
    legend_title='Країни',
    hovermode='x unified',
    legend=dict(
        itemclick='toggle',
        itemdoubleclick='toggleothers'
    )
)


fig.write_html('1.html')