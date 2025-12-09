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
# print(df_tennis.head())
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
horizon = 3  # ridotto perché molti giocatori hanno pochi anni di dati

models = [
    Naive(),
    HistoricAverage(),
    WindowAverage(window_size=3),  # ridotto per adattarsi ai dati disponibili
    SeasonalNaive(season_length=3)  # ridotto per adattarsi ai dati disponibili
]

# Raggruppa per Player e Year per avere una serie temporale per ogni giocatore
df_player_year = df_tennis.groupby(['Player', 'Year'])['FirstServePointsWon'].mean().reset_index()

# Prepare data for StatsForecast con i nomi dei giocatori come unique_id
df_forecast = df_player_year.copy()
df_forecast.columns = ['unique_id', 'ds', 'y']
df_forecast['ds'] = pd.to_datetime(df_forecast['ds'], format='%Y')
sf = StatsForecast(models=models, freq="YE")
sf.fit(df=df_forecast)
preds = sf.predict(h=horizon)
print(preds)

# Seleziona alcuni giocatori specifici per il grafico (es. i primi 5 con più dati)
top_players = df_forecast.groupby('unique_id').size().nlargest(5).index.tolist()
print(f"Giocatori selezionati per il grafico: {top_players}")

# Filtra i dati per i giocatori selezionati
df_plot = df_forecast[df_forecast['unique_id'].isin(top_players)]
preds_plot = preds[preds['unique_id'].isin(top_players)]

# plot the forecasts per ogni giocatore
fig, axes = plt.subplots(len(top_players), 1, figsize=(12, 4*len(top_players)))

for i, player in enumerate(top_players):
    ax = axes[i] if len(top_players) > 1 else axes
    
    # Dati storici del giocatore
    player_data = df_plot[df_plot['unique_id'] == player]
    player_preds = preds_plot[preds_plot['unique_id'] == player]
    
    ax.plot(player_data['ds'], player_data['y'], label='Historical Data', marker='o', linewidth=2)
    ax.plot(player_preds['ds'], player_preds['Naive'], label='Naive', marker='_', linestyle='--')
    ax.plot(player_preds['ds'], player_preds['HistoricAverage'], label='Historic Average', marker='s', linestyle='--')
    ax.plot(player_preds['ds'], player_preds['WindowAverage'], label='Window Average', marker='.', linestyle='--')
    ax.plot(player_preds['ds'], player_preds['SeasonalNaive'], label='Seasonal Naive', marker='d', linestyle='--')
    
    ax.set_xlabel('Year')
    ax.set_ylabel('First Serve Points Won')
    ax.set_title(f'Forecast for {player}')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('forecast_players.png', dpi=150)
print("Grafico salvato come 'forecast_players.png'")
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
