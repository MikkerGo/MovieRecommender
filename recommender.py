# recommender.py

import pandas as pd
import json
from sklearn.metrics.pairwise import cosine_similarity
from custom_ml import CustomTfidfVectorizer

df = None
cosine_sim = None
indices = None
all_titles = None

def levenshtein_distance(s1, s2):
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]

def find_best_match_custom(query_title):
    if not all_titles: return None, 0
    query_title = query_title.lower()
    best_score, best_title = -1, None
    length_tolerance = 5
    for title in all_titles:
        if abs(len(query_title) - len(title)) > length_tolerance + (len(query_title) // 4):
            continue
        distance = levenshtein_distance(query_title, title)
        max_len = max(len(query_title), len(title))
        score = (1 - distance / max_len) * 100 if max_len > 0 else 0
        if score > best_score:
            best_score, best_title = score, title
    return best_title, best_score

def load_and_prepare_data():
    global df, cosine_sim, indices, all_titles
    CSV_FILE = 'imdb_movies.csv'
    print(f"Загрузка данных из '{CSV_FILE}'...")
    try:
        df_full = pd.read_csv(CSV_FILE, usecols=['names', 'genre', 'overview', 'crew', 'score'])
    except FileNotFoundError:
        print(f"ОШИБКА: Файл '{CSV_FILE}' не найден.")
        return False
    df_full.rename(columns={'names': 'title'}, inplace=True)
    df_full.dropna(subset=['title'], inplace=True)
    df_full.drop_duplicates(subset=['title'], keep='first', inplace=True)
    df = df_full.copy()
    for feature in ['genre', 'overview', 'crew', 'score']:
        df[feature] = df[feature].fillna('')
    def extract_names(data_str):
        if not isinstance(data_str, str) or not data_str: return []
        try: return [item['name'] for item in json.loads(data_str.replace("'", "\""))]
        except: return []
    def extract_director(data_str):
        if not isinstance(data_str, str) or not data_str: return []
        try:
            for item in json.loads(data_str.replace("'", "\"")):
                if item.get('job') == 'Director': return [item['name']]
            return []
        except: return []
    df['genre'] = df['genre'].apply(extract_names)
    df['crew'] = df['crew'].apply(extract_director)
    def clean_data(x):
        return [str.lower(i.replace(" ", "")) for i in x] if isinstance(x, list) else ''
    for feature in ['genre', 'crew']:
        df[feature] = df[feature].apply(clean_data)
    def create_soup(x):
        director_str, genre_str = ' '.join(x['crew']), ' '.join(x['genre'])
        return f"{director_str} {director_str} {genre_str} {genre_str} {x['overview']}"
    df['soup'] = df.apply(create_soup, axis=1)

    print("Создание векторов и матрицы сходства с помощью ПРОДВИНУТОГО кастомного TF-IDF...")

    tfidf = CustomTfidfVectorizer(
        stop_words=['a', 'an', 'the', 'in', 'on', 'with'],
        min_df=3,         # Слово должно встретиться как минимум в 3-х фильмах
        max_df=0.85,      # Игнорировать слова, которые есть в >85% фильмов
        norm='l2'         # Включить L2-нормализацию
    )
    
    tfidf_matrix = tfidf.fit_transform(df['soup'])
    # cosine_similarity из sklearn отлично работает с разреженными матрицами
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    df.reset_index(drop=True, inplace=True)
    indices = pd.Series(df.index, index=df['title'])
    all_titles = [title.lower() for title in df['title'].unique()]
    
    print(f"Модель готова к работе! Размер словаря: {len(tfidf.vocabulary_)} слов.")
    return True

def get_recommendations(title, similarity_threshold=75):
    matched_title, score = find_best_match_custom(title)
    
    print(f"Поиск по '{title}': лучший матч '{matched_title}' с оценкой {score:.2f}%")
    
    if score >= similarity_threshold:
        original_title = indices[indices.index.str.lower() == matched_title].index[0]
    else:
        print(f"Низкий балл схожести. Переключаюсь на поиск по франшизе для '{title}'...")
        franchise_movies = df[df['title'].str.contains(title, case=False, na=False)]
        
        if franchise_movies.empty:
            return f"Фильм, похожий на '{title}', не найден...", None
        
        franchise_movies['score'] = pd.to_numeric(franchise_movies['score'], errors='coerce').fillna(0)
        representative_movie = franchise_movies.loc[franchise_movies['score'].idxmax()]
        original_title = representative_movie['title']
        
        print(f"Найдена франшиза. Рекомендации будут основаны на самом популярном фильме: '{original_title}'")
        matched_title = original_title

    idx = indices[original_title]
    sim_scores = sorted(list(enumerate(cosine_sim[idx])), key=lambda x: x[1], reverse=True)[1:11]
    movie_indices = [i[0] for i in sim_scores]
    
    recommended_movies_df = df.iloc[movie_indices][['title', 'overview']]
    recommended_movies_list = recommended_movies_df.to_dict('records')
    
    return recommended_movies_list, matched_title