import numpy as np
import math
import re
from collections import Counter
from scipy.sparse import csr_matrix

class CustomTfidfVectorizer:
    def __init__(self, stop_words=None, min_df=1, max_df=1.0, norm='l2'):
        self.vocabulary_ = {}
        self.idf_ = None
        self._stop_words = set(stop_words) if stop_words else set()
        self.min_df = min_df
        self.max_df = max_df
        self.norm = norm

    def _tokenize(self, text):
        # \b\w\w+\b находит слова длиной 2 и более символов
        tokens = re.findall(r'\b\w\w+\b', text.lower())
        return [word for word in tokens if word not in self._stop_words]

    def _build_vocabulary(self, raw_documents):
        tokenized_docs = [self._tokenize(doc) for doc in raw_documents]
        
        # Считаем частоту документов для каждого слова
        doc_freq = Counter()
        for doc in tokenized_docs:
            doc_freq.update(set(doc))

        # Определяем пороги для min_df и max_df
        num_docs = len(raw_documents)
        max_doc_count = self.max_df if isinstance(self.max_df, int) else self.max_df * num_docs
        min_doc_count = self.min_df if isinstance(self.min_df, int) else self.min_df * num_docs

        # Фильтруем словарь
        word_idx = 0
        for word, freq in doc_freq.items():
            if min_doc_count <= freq <= max_doc_count:
                self.vocabulary_[word] = word_idx
                word_idx += 1
        
        return doc_freq

    def fit(self, raw_documents):
        doc_freq = self._build_vocabulary(raw_documents)
        num_docs = len(raw_documents)
        
        # Вычисляем IDF только для слов, вошедших в итоговый словарь
        self.idf_ = np.zeros(len(self.vocabulary_))
        for word, index in self.vocabulary_.items():
            self.idf_[index] = math.log((num_docs + 1) / (doc_freq[word] + 1)) + 1
        return self

    def transform(self, raw_documents):
        rows, cols, data = [], [], []
        
        for doc_idx, doc in enumerate(raw_documents):
            tokenized_doc = self._tokenize(doc)
            if not tokenized_doc:
                continue
            
            word_counts = Counter(tokenized_doc)
            total_words = len(tokenized_doc)
            
            for word, count in word_counts.items():
                if word in self.vocabulary_:
                    word_idx = self.vocabulary_[word]
                    
                    tf = count / total_words
                    tfidf = tf * self.idf_[word_idx]
                    
                    rows.append(doc_idx)
                    cols.append(word_idx)
                    data.append(tfidf)

        num_docs = len(raw_documents)
        num_features = len(self.vocabulary_)
        tfidf_matrix = csr_matrix((data, (rows, cols)), shape=(num_docs, num_features))

        if self.norm == 'l2':
            norms = np.sqrt(tfidf_matrix.power(2).sum(axis=1))
            norms[norms == 0] = 1.0
            tfidf_matrix = tfidf_matrix.multiply(1 / norms)

        return tfidf_matrix

    def fit_transform(self, raw_documents):
        self.fit(raw_documents)
        return self.transform(raw_documents)