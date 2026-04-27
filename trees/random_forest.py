import numpy as np
from decision_tree import CustomDecisionTreeClassifier


class CustomRandomForestClassifier:
    '''
    Это - каркас класса случайного леса для решения задачи классификации.
    Случайный лес должен уметь обучаться на данных и делать предсказания
    
    Советуется реализовать методы для:
    - Инициализации леса с гиперпараметрами, Например:
        - количество деревьев в лесу
        - параметры для каждого дерева 
        (максимальная глубина, минимальное количество образцов для разбиения и тд, желательно, чтобы они совпадали с параметрами класса CustomDecisionTreeClassifier)
        - и тд.
        Гиперпараметры можете посмотреть в документаци sklearn
        https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
        
        ВАЖНО: необходимо пробрасывать гиперпараметры в конструктор класса в виде аргументов по умолчанию
    - Обучения леса на обучающих данных
    - Предсказание на новых данных
    - Другие вспомогательные методы по необходимости
    '''


    def __init__(
        self,
        n_estimators=100,
        criterion="entropy",
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="all",
        bootstrap=True,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state

        self.trees = []
        self.features = []
        self.n_classes = None
        self.rng = np.random.RandomState(random_state)

    def get_n_subfeatures(self, n_features: int) -> int:
        mf = self.max_features
        if mf in (None, "all"):
            return n_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if mf == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(mf, float):
            return max(1, int(mf * n_features))
        if isinstance(mf, int):
            return min(n_features, mf)
        raise ValueError(f"Unknown max_features: {mf}")

    def bootstrap_indices(self, n_samples: int) -> np.ndarray:
        return self.rng.randint(0, n_samples, size=n_samples)


    def fit(self, X, y):
        '''
        Метод для обучения кастомного случайного леса на обучающих данных X и метках y.

        Это обязательный для реализации метод, он участвует в тестах, советуется не менять его сигнатуру

        ВАЖНО: но если вы все же хотите добавить особые аргументы, сделайте это через аргументы по умолчанию
        '''
        X = np.asarray(X)
        y = np.asarray(y, dtype=int)

        n_samples, n_features = X.shape

        self.n_classes = int(y.max()) + 1

        self.trees = []
        self.features = []

        n_subfeatures = self.get_n_subfeatures(n_features)

        for _ in range(self.n_estimators):
            feature_indices = self.rng.choice(
                n_features, n_subfeatures, replace=False
            )

            if self.bootstrap:
                sample_indices = self.bootstrap_indices(n_samples)
            else:
                sample_indices = np.arange(n_samples)

            X_sample_sub = X[np.ix_(sample_indices, feature_indices)]
            y_sample = y[sample_indices]

            tree = CustomDecisionTreeClassifier(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
            )
            tree.fit(X_sample_sub, y_sample)

            self.trees.append(tree)
            self.features.append(feature_indices)

        return self

    def predict(self, X):
        '''
        Метод для предсказания меток классов для новых данных X кастомным случайным лесом.

        Это обязательный для реализации метод, он участвует в тестах, советуется не менять его сигнатуру

        ВАЖНО: но если вы все же хотите добавить особые аргументы, сделайте это через аргументы по умолчанию
        '''
        X = np.asarray(X)
        n_samples = X.shape[0]
        n_trees = len(self.trees)

        all_preds = np.empty((n_trees, n_samples), dtype=int)

        for i, (tree, feature_indices) in enumerate(
                zip(self.trees, self.features)
        ):
            X_sub = X[:, feature_indices]
            all_preds[i] = tree.predict(X_sub)

        final_preds = np.empty(n_samples, dtype=int)
        for j in range(n_samples):
            votes = all_preds[:, j]
            counts = np.bincount(votes, minlength=self.n_classes)
            final_preds[j] = counts.argmax()

        return final_preds
