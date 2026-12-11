import numpy as np


class MatrixFactorization:
    def __init__(self, n_factors=20, n_epochs=30, lr=0.01, reg=0.05, reg_bias=None,
                 use_bias=True, init_std=0.1, random_state=42):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.reg_bias = reg if reg_bias is None else reg_bias
        self.use_bias = use_bias
        self.init_std = init_std
        self.random_state = random_state

    def fit(self, ratings):
        users = ratings["user_id"].to_numpy()
        items = ratings["item_id"].to_numpy()
        r = ratings["rating"].to_numpy(float)
        self.user_ids_, u = np.unique(users, return_inverse=True)
        self.item_ids_, i = np.unique(items, return_inverse=True)
        self.user_index_ = {uid: n for n, uid in enumerate(self.user_ids_)}
        self.item_index_ = {iid: n for n, iid in enumerate(self.item_ids_)}

        rng = np.random.default_rng(self.random_state)
        P = rng.normal(0, self.init_std, (len(self.user_ids_), self.n_factors))
        Q = rng.normal(0, self.init_std, (len(self.item_ids_), self.n_factors))
        bu = np.zeros(len(self.user_ids_))
        bi = np.zeros(len(self.item_ids_))
        mu = r.mean()

        lr, reg, reg_b = self.lr, self.reg, self.reg_bias
        order = np.arange(len(r))
        self.train_curve_ = []
        for _ in range(self.n_epochs):
            rng.shuffle(order)
            for n in order:
                uu, ii = u[n], i[n]
                pu, qi = P[uu], Q[ii]
                err = r[n] - (mu + bu[uu] + bi[ii] + pu @ qi)
                if self.use_bias:
                    bu[uu] += lr * (err - reg_b * bu[uu])
                    bi[ii] += lr * (err - reg_b * bi[ii])
                P[uu] = pu + lr * (err * qi - reg * pu)
                Q[ii] = qi + lr * (err * pu - reg * qi)
            pred = mu + bu[u] + bi[i] + np.einsum("ij,ij->i", P[u], Q[i])
            self.train_curve_.append(float(np.sqrt(np.mean((r - pred) ** 2))))

        self.mu_, self.bu_, self.bi_, self.P_, self.Q_ = mu, bu, bi, P, Q
        return self

    def predict(self, pairs):
        u = np.array([self.user_index_.get(x, -1) for x in pairs["user_id"]])
        i = np.array([self.item_index_.get(x, -1) for x in pairs["item_id"]])
        known_u, known_i = u >= 0, i >= 0
        pred = np.full(len(pairs), self.mu_)
        pred[known_u] += self.bu_[u[known_u]]
        pred[known_i] += self.bi_[i[known_i]]
        both = known_u & known_i
        pred[both] += np.einsum("ij,ij->i", self.P_[u[both]], self.Q_[i[both]])
        return pred
