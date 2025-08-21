import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
#import random
#import tensorflow as tf
#from tensorflow.python.keras.models import load_model
#from tensorflow.python.keras.models import Sequential, load_model
#from tensorflow.python.keras.layers import Dense, Dropout
import tkinter as tk
from tkinter import messagebox

# Загрузка данных монстров
def load_monster_data():
    df = pd.read_csv('Dd5e_monsters.csv')
    return preprocess_data(df)

# Загрузка данных игроков
def load_player_data():
    return pd.read_csv("ddnd_characters_new.csv")

# Загрузка модели из файла
model_monsters = joblib.load('model_monsters.joblib')
model_players = joblib.load('model_players.joblib')


# Функция для обработки данных монстров
def preprocess_data(df):
    df['Race'] = df['Race + alignment'].apply(lambda x: x.split(',')[0].split(' (')[0])
    df['Alignment'] = df['Race + alignment'].apply(lambda x: x.split(',')[1].split(' (')[0])
    df['HP'] = df['HP'].apply(lambda x: int(x.split(' (')[0]))
    df['Armor'] = df['Armor'].apply(lambda x: int(x.split(' (')[0]))
    df['Challenge Rating'] = df['Challenge rating  (XP)'].apply(
        lambda x: float(x.split(' (')[0]) if '/' not in x else float(eval(x.split(' (')[0])))
    df['XP'] = df['Challenge rating  (XP)'].apply(lambda x: int(x.split('(')[1].split(' XP')[0].replace(',', '')))
    df = df.drop(['Race + alignment', 'Challenge rating  (XP)'], axis=1)
    return df

# Загрузка таблицы опыта
xp_table = {
    'Easy': [25, 50, 75, 125, 250, 300, 400, 500, 600, 800, 1000, 1100, 1200, 1400, 1600, 2000, 2100, 2400, 2800],
    'Medium': [50, 100, 150, 250, 500, 600, 800, 1000, 1200, 1600, 2000, 2200, 2500, 2800, 3200, 3900, 4200, 4900,
               5700],
    'Hard': [75, 150, 225, 375, 750, 900, 1200, 1500, 1800, 2400, 3000, 3400, 3800, 4300, 4800, 5900, 6300, 7300, 8500],
    'Deadly': [100, 200, 300, 500, 1100, 1300, 1800, 2000, 2400, 3200, 3900, 4500, 5000, 5700, 6400, 7900, 8500, 10000,
               11500]
}

# Функция для расчета опыта
def calculate_xp_threshold(player_levels):
    max_level = len(xp_table['Easy'])  # Максимальный уровень, поддерживаемый таблицей опыта
    xp_easy = sum(xp_table['Easy'][min(level, max_level) - 1] for level in player_levels)
    xp_medium = sum(xp_table['Medium'][min(level, max_level) - 1] for level in player_levels)
    xp_hard = sum(xp_table['Hard'][min(level, max_level) - 1] for level in player_levels)
    xp_deadly = sum(xp_table['Deadly'][min(level, max_level) - 1] for level in player_levels)
    return xp_easy, xp_medium, xp_hard, xp_deadly



# Функция для генерации случайных столкновений
def generate_encounter(n_players, player_levels, n_monsters, difficulty):
    xp_easy, xp_medium, xp_hard, xp_deadly = calculate_xp_threshold(player_levels)
    if difficulty == 'Easy':
        threshold = xp_easy
        min_difficulty = 0
        max_difficulty = xp_easy
    elif difficulty == 'Medium':
        threshold = xp_medium
        min_difficulty = xp_easy
        max_difficulty = xp_medium
    elif difficulty == 'Hard':
        threshold = xp_hard
        min_difficulty = xp_medium
        max_difficulty = xp_hard
    elif difficulty == 'Deadly':
        threshold = xp_deadly
        min_difficulty = xp_hard
        max_difficulty = xp_deadly
    else:
        raise ValueError("Invalid difficulty level. Choose from 'Easy', 'Medium', 'Hard', 'Deadly'.")

    min_threshold = min_difficulty
    max_threshold = max_difficulty
    selected_monsters = []
    available_monsters = df[(df['XP'] >= min_threshold) & (df['XP'] <= max_threshold)].copy()

    if len(available_monsters) < n_monsters:
        raise ValueError("Not enough monsters with the required XP range.")

    selected_monsters = available_monsters.sample(n=n_monsters, replace=False)['Name'].tolist()

    print(f"Selected monsters: {selected_monsters}")

    monsters_xp = sum(df.loc[df['Name'] == name, 'XP'].values[0] for name in selected_monsters)

    if monsters_xp <= threshold:
        return (f"The encounter is {difficulty} — its XP value of {monsters_xp} XP is lower than the party's "
                f"{difficulty} threshold of {threshold} XP."), selected_monsters
    else:
        return (f"The encounter is too difficult — its XP value of {monsters_xp} XP exceeds the party's "
                f"{difficulty} threshold of {threshold} XP."), selected_monsters


# Функция для предсказания сложности встречи
def predict_encounter_difficulty(model_monsters, model_players, n_players, player_levels, n_monsters, difficulty,
                                 selected_monsters):
    xp_easy, xp_medium, xp_hard, xp_deadly = calculate_xp_threshold(player_levels)

    if difficulty == 'Easy':
        threshold = xp_easy
    elif difficulty == 'Medium':
        threshold = xp_medium
    elif difficulty == 'Hard':
        threshold = xp_hard
    elif difficulty == 'Deadly':
        threshold = xp_deadly
    else:
        raise ValueError("Invalid difficulty level. Choose from 'Easy', 'Medium', 'Hard', 'Deadly'.")

    # Выбор случайных игроков
    available_players = stats_df[stats_df['Level'].isin(player_levels)].copy()

    if len(available_players) < n_players:
        raise ValueError("Not enough players with the required levels.")

    selected_players = available_players.sample(n=n_players, replace=False)['Name'].tolist()

    print(f"Selected players: {selected_players}")

    # Расчет характеристик выбранных игроков
    selected_players_df = stats_df[stats_df['Name'].isin(selected_players)]
    avg_level = selected_players_df['Level'].mean()
    '''
    avg_hp = selected_players_df['HP'].mean()
    avg_strength = selected_players_df['Strength'].mean()
    avg_dexterity = selected_players_df['Dexterity'].mean()
    avg_constitution = selected_players_df['Constitution'].mean()
    avg_intelligence = selected_players_df['Intelligence'].mean()
    avg_wisdom = selected_players_df['Wisdom'].mean()
    avg_charisma = selected_players_df['Charisma'].mean()
    '''

    # Предсказание сложности встречи для монстров
    selected_features_monsters = np.array(
        [df.loc[df['Name'] == name, ['HP', 'Armor', 'Challenge Rating']].values[0] for name in selected_monsters])
    selected_features_monsters = scaler.transform(selected_features_monsters)

    predicted_xp = model_monsters.predict(selected_features_monsters).flatten()
    total_predicted_xp = np.sum(predicted_xp)# np.mean(predicted_xp)

    # Предсказание уровня игроков
    selected_features_players = np.array([selected_players_df.loc[
                                              selected_players_df['Name'] == name, ['HP', 'Strength', 'Dexterity',
                                                                                    'Constitution', 'Intelligence',
                                                                                    'Wisdom', 'Charisma']].values[0] for
                                          name in selected_players])
    selected_features_players = scaler_players.transform(selected_features_players)

    predicted_levels = model_players.predict(selected_features_players).flatten()
    sum_predicted_level = 0
    if avg_level <= 5:
        sum_predicted_level = np.sum(predicted_levels)*5#np.mean(predicted_levels)
    elif 5 < avg_level <= 10:
        sum_predicted_level = np.sum(predicted_levels)*10#np.mean(predicted_levels)
    elif 10 < avg_level <= 15:
        sum_predicted_level = np.sum(predicted_levels)*20#np.mean(predicted_levels)
    elif 15 < avg_level <= 20:
        sum_predicted_level = np.sum(predicted_levels)*100#np.mean(predicted_levels)

    # Сравнение предсказанного опыта монстров с пороговым значением
    if total_predicted_xp <= sum_predicted_level:
        return (f"The encounter is {difficulty} — its predicted XP value of {total_predicted_xp} "
                f"XP is lower than the party's {difficulty} threshold of {sum_predicted_level} XP.")
    else:
        return (f"The encounter is too difficult — its predicted XP value of {total_predicted_xp} "
                f"XP exceeds the party's {difficulty} threshold of {sum_predicted_level} XP.")


# Загрузка данных
df = load_monster_data()
stats_df = load_player_data()

# Подготовка данных для модели монстров
features = df[['HP', 'Armor', 'Challenge Rating']].values
labels = df['XP'].values

# Разделение данных на обучающий и тестовый наборы
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# Нормализация данных
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
'''
# Создание модели монстров
model_monsters = Sequential()
model_monsters.add(Dense(128, input_dim=3, activation='relu'))
model_monsters.add(Dropout(0.2))
model_monsters.add(Dense(64, activation='relu'))
model_monsters.add(Dropout(0.2))
model_monsters.add(Dense(32, activation='relu'))
model_monsters.add(Dense(1, activation='linear'))

# Компиляция модели монстров
model_monsters.compile(loss='mean_squared_error', optimizer='adam')

# Обучение модели монстров
history = model_monsters.fit(X_train, y_train, epochs=200, batch_size=32, validation_split=0.2, verbose=1)

# Оценка модели монстров
loss = model_monsters.evaluate(X_test, y_test, verbose=0)
print(f'Model loss for monsters: {loss}')
'''
# Подготовка данных для модели игроков
player_features = stats_df[['HP', 'Strength', 'Dexterity', 'Constitution', 'Intelligence', 'Wisdom', 'Charisma']].values
player_labels = stats_df['Level'].values

# Разделение данных на обучающий и тестовый наборы
X_train_players, X_test_players, y_train_players, y_test_players = train_test_split(player_features, player_labels,
                                                                                    test_size=0.2, random_state=42)

# Нормализация данных
scaler_players = StandardScaler()
X_train_players = scaler_players.fit_transform(X_train_players)
X_test_players = scaler_players.transform(X_test_players)
'''
#Закомментирован, т.к. работа с моделью была сделана в kaggle.com notebook
# Создание модели игроков
model_players = Sequential()
model_players.add(Dense(128, input_dim=7, activation='relu'))
model_players.add(Dropout(0.2))
model_players.add(Dense(64, activation='relu'))
model_players.add(Dropout(0.2))
model_players.add(Dense(32, activation='relu'))
model_players.add(Dense(1, activation='linear'))

# Компиляция модели игроков
model_players.compile(loss='mean_squared_error', optimizer='adam')

# Обучение модели игроков
history_players = model_players.fit(X_train_players, y_train_players, epochs=200, batch_size=32, validation_split=0.2,
                                    verbose=1)

# Оценка модели игроков
loss_players = model_players.evaluate(X_test_players, y_test_players, verbose=0)
print(f'Model loss for players: {loss_players}')

# Сохранение модели в файл
joblib.dump(model_monsters, 'model_monsters.joblib')
joblib.dump(model_players, 'model_players.joblib')
'''

# Создание GUI с использованием Tkinter
def create_gui():
    def on_submit():
        try:
            n_players = int(entry_n_players.get())
            # Проверка, что количество уровней игроков соответствует количеству игроков
            if len(entry_levels) < n_players:
                raise ValueError("Not all player levels have been entered.")

            player_levels = [int(entry.get()) for entry in entry_levels[:n_players]]
            if any(level > 20 for level in player_levels):
                raise ValueError("Player levels should not exceed 20.")

            n_monsters = int(entry_n_monsters.get())
            difficulty = entry_difficulty.get()
            if difficulty not in ['Easy', 'Medium', 'Hard', 'Deadly']:
                raise ValueError("Invalid difficulty level. Choose from 'Easy', 'Medium', 'Hard', 'Deadly'.")

            # Генерация столкновения
            result, selected_monsters = generate_encounter(n_players, player_levels, n_monsters, difficulty)
            print(result)

            # Предсказание сложности встречи
            result_prediction = predict_encounter_difficulty(model_monsters, model_players, n_players, player_levels,
                                                             n_monsters, difficulty, selected_monsters)
            print(result_prediction)

            slem_mon = selected_monsters
            slem_mon = ', '.join(slem_mon)
            # Отображение результатов в GUI
            result_text.delete(1.0, tk.END)
            result_text.insert(tk.END, "The Encounter was generated!\nLet's see how it looks in usual D&D:\n"+ "You are against:\n" +
                               slem_mon + "\n" + result + "\n\n" + "Let's see how it looks like from generated model:\n" + result_prediction)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def update_player_amount():

        try:
            n_players = int(entry_n_players.get())
            if n_players > 6:
                messagebox.showerror("Error", "Please enter a valid number of players (max 6)")
                return  # Прекращаем выполнение функции при ошибке

            # Очищаем предыдущие метки уровней игроков (если они есть)
            for widget in player_labels + entry_levels:
                widget.destroy()
            player_labels.clear()
            entry_levels.clear()

            # Добавляем новые метки для уровней игроков
            max_columns = 3  # Максимальное количество столбцов перед переходом на новую строку
            row_offset = 1  # Строка, начиная с которой будут добавляться элементы
            for i in range(n_players):
                column = (i % max_columns) * 2
                row = row_offset + (i // max_columns) * 1
                label = tk.Label(root, text=f"Level of Player {i+1}:")
                label.grid(row=row, column=column, padx=10, pady=5)
                entry = tk.Entry(root)
                entry.grid(row=row, column=column + 1, padx=10, pady=5)
                player_labels.append(label)
                entry_levels.append(entry)
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid number of players (max 6)")
            return  # Прекращаем выполнение функции при ошибке

    # Создание окна
    root = tk.Tk()
    root.title("D&D Encounter Generator")

    # Создание элементов интерфейса
    tk.Label(root, text="Number of Players:").grid(row=0, column=0, padx=10, pady=5)
    entry_n_players = tk.Entry(root)
    entry_n_players.grid(row=0, column=1, padx=10, pady=5)

    update_button = tk.Button(root, text="Update Players amount", command=update_player_amount)
    update_button.grid(row=0, column=2, padx=10, pady=5)

    tk.Label(root, text="Player Levels:").grid(row=1, column=0, padx=10, pady=5)
    player_labels = []
    entry_levels = []

    tk.Label(root, text="Number of Monsters:").grid(row=6, column=0, padx=10, pady=5)
    entry_n_monsters = tk.Entry(root)
    entry_n_monsters.grid(row=6, column=1, padx=10, pady=5)

    tk.Label(root, text="Difficulty Level:").grid(row=7, column=0, padx=10, pady=5)
    entry_difficulty = tk.Entry(root)
    entry_difficulty.grid(row=7, column=1, padx=10, pady=5)

    submit_button = tk.Button(root, text="Generate Encounter", command=on_submit)
    submit_button.grid(row=8, column=0, columnspan=2, pady=10)

    result_text = tk.Text(root, height=10, width=80)
    result_text.grid(row=9, column=0, columnspan=3, padx=10, pady=5)

    root.mainloop()

# Запуск GUI
create_gui()