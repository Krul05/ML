import numpy as np

class DecisionTreeNode:
    '''
    Это - каркас класса узла дерева решений.
    Каждый узел может быть либо внутренним узлом, содержащим разбиение выборки,
    либо листом (листовым узлом), содержащим предсказанное значение.
    
    Советуется реализовать методы для:
    - Инициализации узла с параметрами
    - Определения, является ли узел листом
    - Хранения информации о разбиении (например, индекс признака и порог)
    - Хранения предсказанного значения для листовых узлов
    - Другие вспомогательные методы по необходимости
    '''

    def __init__(self, feature_index=None, threshold=None,
                 left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self):
        return self.value is not None


class CustomDecisionTreeClassifier:
    '''
    Это - каркас класса дерева решений для решения задачи классификации.
    Дерево решений должно уметь обучаться на данных и делать предсказания
    
    Советуется реализовать методы для:
    - Инициализации дерева с гиперпараметрами, Например:
        - выбор оценки "качества" разбиения выборки (gini, entropy и тд)
        - максимальную глубину, 
        - минимальное количество образцов для разбиения
        - и тд.
        Гиперпараметры можете посмотреть в документаци sklearn
        https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
        
        ВАЖНО: необходимо пробрасывать гиперпараметры в конструктор класса в виде аргументов по умолчанию

    - Обучения дерева на обучающих данных
    - Предсказание на новых данных
    - Другие вспомогательные методы по необходимости
    '''
    
    def __init__(
        self,
        criterion="entropy",
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1
    ):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self.root = None
        self.n_classes = None
        self.X = None
        self.y = None


    def impurity(self, counts, n):
        if n == 0:
            return 0.0

        p = counts.astype(float) / n

        if self.criterion == "gini":
            return 1.0 - np.sum(p * p)

        elif self.criterion == "entropy":
            mask = p > 0
            p = p[mask]
            return -np.sum(p * np.log2(p))
        else:
            raise ValueError(f"Неизвестный критерий: {self.criterion}")

    def best_split(self, indices, y_node):

        X = self.X
        n_samples = indices.size
        if n_samples < self.min_samples_split:
            return None, None, None, None

        parent_counts = np.bincount(y_node, minlength=self.n_classes)
        parent_impurity = self.impurity(parent_counts, n_samples)

        best_gain = 0.0
        best_feature = None
        best_threshold = None

        n_features = X.shape[1]

        for feature_index in range(n_features):
            x_column = X[indices, feature_index]

            if np.all(x_column == x_column[0]):
                continue

            sorted_idx = np.argsort(x_column)
            x_sorted = x_column[sorted_idx]
            y_sorted = y_node[sorted_idx]

            right_counts = np.bincount(y_sorted, minlength=self.n_classes)
            left_counts = np.zeros(self.n_classes, dtype=int)

            n_left = 0
            n_right = n_samples

            for i in range(n_samples - 1):
                c = y_sorted[i]
                left_counts[c] += 1
                right_counts[c] -= 1
                n_left += 1
                n_right -= 1

                if x_sorted[i] == x_sorted[i + 1]:
                    continue

                if (n_left < self.min_samples_leaf or
                        n_right < self.min_samples_leaf):
                    continue

                impurity_left = self.impurity(left_counts, n_left)
                impurity_right = self.impurity(right_counts, n_right)
                weighted_impurity = (
                    n_left * impurity_left + n_right * impurity_right
                ) / n_samples

                gain = parent_impurity - weighted_impurity

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_index
                    best_threshold = x_sorted[i]

        if best_feature is None:
            return None, None, None, None

        x_column_best = X[indices, best_feature]
        left_mask = x_column_best <= best_threshold
        left_indices = indices[left_mask]
        right_indices = indices[~left_mask]

        if (left_indices.size < self.min_samples_leaf or
                right_indices.size < self.min_samples_leaf):
            return None, None, None, None

        return best_feature, best_threshold, left_indices, right_indices

    def build_tree(self, indices, depth=0):
        y_node = self.y[indices]
        n_samples = indices.size

        class_counts = np.bincount(y_node, minlength=self.n_classes)
        num_classes = np.count_nonzero(class_counts)
        most_common_class = class_counts.argmax()

        if (depth >= self.max_depth or
                num_classes == 1 or
                n_samples < self.min_samples_split):
            return DecisionTreeNode(value=most_common_class)

        feature_index, threshold, left_idx, right_idx = self.best_split(indices, y_node)

        if feature_index is None:
            return DecisionTreeNode(value=most_common_class)

        left_subtree = self.build_tree(left_idx, depth + 1)
        right_subtree = self.build_tree(right_idx, depth + 1)

        return DecisionTreeNode(
            feature_index=feature_index,
            threshold=threshold,
            left=left_subtree,
            right=right_subtree
        )




    def predict_one(self, x, node):

        while not node.is_leaf():
            if x[node.feature_index] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value

    def fit(self, X, y):
        '''
        Метод для обучения кастомного решающего дерева на обучающих данных X и метках y.

        Это обязательный для реализации метод, он участвует в тестах, советуется не менять его сигнатуру

        ВАЖНО: но если вы все же хотите добавить особые аргументы, сделайте это через аргументы по умолчанию
        '''
        X = np.asarray(X)
        y = np.asarray(y, dtype=int)

        self.X = X
        self.y = y

        self.n_classes = int(y.max()) + 1

        indices = np.arange(X.shape[0])
        self.root = self.build_tree(indices, depth=0)
        return self

    def predict(self, X):
        '''
        Метод для предсказания меток классов для новых данных X кастомным решающим деревом.

        Это обязательный для реализации метод, он участвует в тестах, советуется не менять его сигнатуру

        ВАЖНО: но если вы все же хотите добавить особые аргументы, сделайте это через аргументы по умолчанию
        '''
        X = np.asarray(X)
        return np.array([self.predict_one(x, self.root) for x in X])
