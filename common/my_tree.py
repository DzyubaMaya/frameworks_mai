"""Собственная реализация решающего дерева CART (ЛР3). Используется также в ЛР4 и ЛР5."""
import numpy as np


class Binner:
    """Квантизация признаков: значение признака заменяется номером интервала (бина)."""

    def __init__(self, max_bins=255):
        self.max_bins = max_bins

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.thresholds_ = []
        for j in range(X.shape[1]):
            u = np.unique(X[:, j])
            if len(u) <= self.max_bins:
                t = (u[:-1] + u[1:]) / 2                      # все пороги между соседними значениями
            else:
                q = np.linspace(0, 1, self.max_bins + 1)[1:-1]
                t = np.unique(np.quantile(X[:, j], q))        # пороги по квантилям
            self.thresholds_.append(t)
        self.n_bins_ = max(len(t) for t in self.thresholds_) + 1
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        Xb = np.empty(X.shape, dtype=np.int32)
        for j, t in enumerate(self.thresholds_):
            # номер бина = число порогов, строго меньших x; тогда x <= t_b  <=>  bin(x) <= b
            Xb[:, j] = np.searchsorted(t, X[:, j], side='left')
        return Xb

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class MyDecisionTree:
    """CART-дерево: бинарная классификация (gini) или регрессия (MSE)."""

    def __init__(self, task='classification', max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, class_weight=None, max_bins=255, random_state=None):
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features      # None | 'sqrt' | 'log2' | float (доля) | int
        self.class_weight = class_weight      # None | 'balanced'
        self.max_bins = max_bins
        self.random_state = random_state

    # ---------- обучение ----------
    def fit(self, X, y, sample_weight=None):
        self.binner_ = Binner(self.max_bins).fit(X)
        return self.fit_binned(self.binner_.transform(X), y, sample_weight, self.binner_.n_bins_)

    def _n_features_to_try(self, f):
        mf = self.max_features
        if mf is None:
            return f
        if mf == 'sqrt':
            return max(1, int(np.sqrt(f)))
        if mf == 'log2':
            return max(1, int(np.log2(f)))
        if isinstance(mf, float):
            return max(1, int(mf * f))
        return min(f, int(mf))

    def fit_binned(self, Xb, y, sample_weight=None, n_bins=None):
        """Обучение на уже квантованных данных (используется ансамблями, чтобы квантовать один раз)."""
        y = np.asarray(y, dtype=float)
        n, f = Xb.shape
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float).copy()
        if self.task == 'classification' and self.class_weight == 'balanced':
            for c in (0, 1):
                w[y == c] *= n / (2 * max((y == c).sum(), 1))
        B = int(Xb.max()) + 1 if n_bins is None else n_bins
        rng = np.random.default_rng(self.random_state)
        k = self._n_features_to_try(f)
        max_depth = np.inf if self.max_depth is None else self.max_depth
        wy = w * y

        feature, bin_, left, right, value = [], [], [], [], []
        importances = np.zeros(f)

        def new_leaf(idx):
            feature.append(-1); bin_.append(-1); left.append(-1); right.append(-1)
            value.append(wy[idx].sum() / w[idx].sum())
            return len(value) - 1

        root_idx = np.arange(n)
        stack = [(new_leaf(root_idx), root_idx, 0)]
        self.depth_ = 0
        while stack:
            node, idx, depth = stack.pop()
            self.depth_ = max(self.depth_, depth)
            # критерии остановки
            if depth >= max_depth or len(idx) < max(self.min_samples_split, 2 * self.min_samples_leaf):
                continue
            yi = y[idx]
            if yi.min() == yi.max():                      # узел чистый
                continue
            feats = np.sort(rng.choice(f, k, replace=False)) if k < f else np.arange(f)
            split = self._best_split(Xb[np.ix_(idx, feats)], w[idx], wy[idx], B)
            if split is None:
                continue
            gain, j_local, b = split
            j = feats[j_local]
            mask = Xb[idx, j] <= b
            importances[j] += gain
            feature[node], bin_[node] = j, b
            l_idx, r_idx = idx[mask], idx[~mask]
            left[node], right[node] = new_leaf(l_idx), new_leaf(r_idx)
            stack.append((left[node], l_idx, depth + 1))
            stack.append((right[node], r_idx, depth + 1))

        self.feature_, self.bin_ = np.array(feature), np.array(bin_)
        self.left_, self.right_ = np.array(left), np.array(right)
        self.value_ = np.array(value, dtype=float)
        self.n_leaves_ = int((self.left_ == -1).sum())
        self.feature_importances_ = importances / importances.sum() if importances.sum() > 0 else importances
        return self

    def _best_split(self, Xs, w, wy, B):
        """Лучшее разбиение «bin <= b» по всем признакам подвыборки Xs (m x k) за один проход."""
        m, k = Xs.shape
        if B < 2:
            return None
        # индекс ячейки (признак, бин) в плоском массиве размера k*B
        flat = (Xs + np.arange(k) * B).ravel()
        size = k * B
        cnt = np.bincount(flat, minlength=size).reshape(k, B)
        W = np.bincount(flat, weights=np.repeat(w, k), minlength=size).reshape(k, B)
        S = np.bincount(flat, weights=np.repeat(wy, k), minlength=size).reshape(k, B)
        # статистики левой части для каждого порога — накопленные суммы по бинам
        cnt_l = np.cumsum(cnt, axis=1)[:, :-1]
        W_l = np.cumsum(W, axis=1)[:, :-1]
        S_l = np.cumsum(S, axis=1)[:, :-1]
        W_t, S_t = w.sum(), wy.sum()
        W_r, S_r = W_t - W_l, S_t - S_l
        valid = (cnt_l >= self.min_samples_leaf) & (m - cnt_l >= self.min_samples_leaf)
        with np.errstate(divide='ignore', invalid='ignore'):
            if self.task == 'regression':
                gain = S_l ** 2 / W_l + S_r ** 2 / W_r - S_t ** 2 / W_t
            else:
                parent = 2 * S_t * (W_t - S_t) / W_t
                gain = parent - 2 * S_l * (W_l - S_l) / W_l - 2 * S_r * (W_r - S_r) / W_r
        gain = np.where(valid, gain, -np.inf)
        j, b = np.unravel_index(np.argmax(gain), gain.shape)
        if not np.isfinite(gain[j, b]) or gain[j, b] <= 1e-12 * max(abs(S_t), 1):
            return None
        return gain[j, b], j, b


    def apply_binned(self, Xb):
        """Номер листа для каждого объекта: все объекты спускаются по дереву одновременно."""
        node = np.zeros(len(Xb), dtype=np.int64)
        active = np.where(self.left_[node] != -1)[0]
        while len(active):
            nd = node[active]
            go_left = Xb[active, self.feature_[nd]] <= self.bin_[nd]
            node[active] = np.where(go_left, self.left_[nd], self.right_[nd])
            active = active[self.left_[node[active]] != -1]
        return node

    def predict_value_binned(self, Xb):
        return self.value_[self.apply_binned(Xb)]

    def apply(self, X):
        return self.apply_binned(self.binner_.transform(X))

    def predict_proba(self, X):
        p = self.predict_value_binned(self.binner_.transform(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        v = self.predict_value_binned(self.binner_.transform(X))
        return (v >= 0.5).astype(int) if self.task == 'classification' else v
