import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from utilsforecast.plotting import plot_series
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import *
from statsforecast import StatsForecast
from statsforecast.models import Naive, HistoricAverage, WindowAverage, SeasonalNaive
import os

# load and investigate the data here:
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'tennis_stats.csv')
df_tennis = pd.read_csv(csv_path)
print(df_tennis.head())
# print('Break points opportunities:')
# print(df_tennis.BreakPointsOpportunities.unique())
# print('Winnings:')
# print(df_tennis.Winnings.unique())

# perform exploratory analysis here:
# plt.scatter(df_tennis['BreakPointsOpportunities'], df_tennis['Winnings'])
# plt.show()
#firstserve points won somma per anno
df_first_serve_points_won_per_year = df_tennis.groupby('Year')['FirstServePointsWon'].mean()
# #grafico a linee anno e first serve points won
# plt.plot(df_first_serve_points_won_per_year.index, df_first_serve_points_won_per_year.values)
# plt.xlabel('Year')
# plt.ylabel('First Serve Points Won')
# plt.title('Mean of the First Serve Points Won Over the Years')
# plt.show()

# prediction through baseline models
horizon = 7

models = [
    Naive(),
    HistoricAverage(),
    WindowAverage(window_size=7),
    SeasonalNaive(season_length=7)
]
df_forecast = df_first_serve_points_won_per_year.reset_index()
df_forecast.columns = ['ds', 'y']
df_forecast['ds'] = pd.to_datetime(df_forecast['ds'], format='%Y')
df_forecast['unique_id'] = 'first_serve_points_won'
sf = StatsForecast(models=models, freq="YE")
sf.fit(df=df_forecast)
preds = sf.predict(h=horizon)
print(preds)
# plot the forecasts
plt.figure(figsize=(10, 6))
plt.plot(df_forecast['ds'], df_forecast['y'], label='Historical Data', marker='o')
plt.plot(preds['ds'], preds['Naive'], label='Naive Forecast', marker='_')
plt.plot(preds['ds'], preds['HistoricAverage'], label='Historic Average Forecast', marker='s')
plt.plot(preds['ds'], preds['WindowAverage'], label='Window Average Forecast', marker='.')
plt.plot(preds['ds'], preds['SeasonalNaive'], label='Seasonal Naive Forecast', marker='d')
plt.xlabel('Year')
plt.ylabel('First Serve Points Won')
plt.title('Forecasting First Serve Points Won')
plt.legend()
plt.show()

## perform single feature linear regressions here:
# lr = LinearRegression()
# X = df_tennis[['BreakPointsOpportunities']]
# y = df_tennis[['Winnings']]
# X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, test_size=0.2)
# lr.fit(X_train, y_train)
# print('Single feature linear regression:')
# print('score train')
# print(lr.score(X_train, y_train))
# print('score test')
# print(lr.score(X_test, y_test))
# plt.scatter(X, y)
# plt.plot(X, lr.predict(X), color='red')
# plt.show()
# print('coefficients')
# print(lr.coef_)
# print('intercept')
# print(lr.intercept_)
# # print('Winnings = 0.0001 * BreakPointsOpportunities + 0.0001')

# ## perform two feature linear regressions here:

# lr = LinearRegression()
# X = df_tennis[['BreakPointsOpportunities', 'FirstServeReturnPointsWon']]
# y = df_tennis[['Winnings']]
# X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, test_size=0.2)
# lr.fit(X_train, y_train)
# print('Two feature linear regression:')
# print('score train')
# print(lr.score(X_train, y_train))
# print('score test')
# print(lr.score(X_test, y_test))
# print('coefficients')
# print(lr.coef_)
# print('intercept')
# print(lr.intercept_)

# ## perform multiple feature linear regressions here:
# mlr = LinearRegression()

# X = df_tennis[['FirstServe', 'FirstServePointsWon', 'FirstServeReturnPointsWon', 'SecondServePointsWon', 'SecondServeReturnPointsWon', 'Aces', 'BreakPointsConverted', 'BreakPointsFaced', 'BreakPointsOpportunities', 'BreakPointsSaved', 'DoubleFaults', 'ReturnGamesPlayed', 'ReturnGamesWon', 'ReturnPointsWon', 'ServiceGamesPlayed', 'ServiceGamesWon', 'TotalPointsWon', 'TotalServicePointsWon']]
# y = df_tennis[['Winnings']]
# X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, test_size=0.2)
# mlr.fit(X_train, y_train)
# print('Multiple feature linear regression:')
# print('score train')
# print(mlr.score(X_train, y_train))
# print('score test')
# print(mlr.score(X_test, y_test))
# print('coefficients')
# print(mlr.coef_)
# print('intercept')
# print(mlr.intercept_)
