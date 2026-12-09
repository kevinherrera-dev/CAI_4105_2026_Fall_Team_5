"""KNN collaborative filtering for Challenge 3 (Steps 3-4, Kevin Herrera).

Two of the required models, plus the user/item bias baseline they can center on:

    from knn import KNNRecommender, BiasBaseline
    evaluate("User KNN", KNNRecommender(kind="user", k=20, similarity="cosine"))
    evaluate("Item KNN", KNNRecommender(kind="item", k=20, similarity="cosine"))

Both follow the shared `fit(ratings)` / `predict(pairs)` interface from helpers.py, so
`evaluate()` controls which ratings they see. Everything (matrix, means, biases,
similarities) is learned inside `fit()` from the ratings it is given: the training fold only.

How a prediction is made, for user u and item i (user-based; item-based swaps the roles):
    1. Neighbors: the users who rated item i, ranked by similarity to u. Keep the top k
       with similarity > 0.
    2. Prediction = base(u, i) + weighted average of the neighbors' residuals on item i,
       where residual = neighbor's rating - base(neighbor, i) and weights = similarities.
    `centering` picks the base:
        "none"     base = 0, so the prediction is a weighted average of raw ratings
        "mean"     base = the user's average rating (removes harsh vs generous raters)
        "baseline" base = global mean + user bias + item bias (also removes popular items)
"""
import numpy as np

from helpers import build_matrix

SIMILARITIES = ("cosine", "pearson", "msd")
CENTERINGS = ("none", "mean", "baseline")


def fit_biases(R, M, reg=10, n_iter=15):
    """Regularized biases for a matrix R (NaN blanks, M = filled mask).

    Returns (global mean, row biases, column biases) such that a rating is roughly
    mean + row_bias + col_bias. `reg` shrinks biases of rows/columns with few ratings
    toward 0, so a user with 13 ratings isn't trusted as much as one with 80.
    """
    mu = R[M].mean()
    filled = np.where(M, R, 0.0)
    b_row, b_col = np.zeros(R.shape[0]), np.zeros(R.shape[1])
    for _ in range(n_iter):
        b_col = ((filled - mu - b_row[:, None]) * M).sum(axis=0) / (reg + M.sum(axis=0))
        b_row = ((filled - mu - b_col[None, :]) * M).sum(axis=1) / (reg + M.sum(axis=1))
    return mu, b_row, b_col


class BiasBaseline:
    """Global mean + user bias + item bias. Not KNN: the reference the baseline-centered KNN builds on."""

    def __init__(self, reg=10):
        self.reg = reg

    def fit(self, ratings):
        matrix = build_matrix(ratings)
        R = matrix.to_numpy(float)
        self.users_, self.items_ = matrix.index, matrix.columns
        self.mu_, self.b_user_, self.b_item_ = fit_biases(R, ~np.isnan(R), self.reg)
        return self

    def predict(self, pairs):
        u = self.users_.get_indexer(pairs["user_id"])
        i = self.items_.get_indexer(pairs["item_id"])
        b_u = np.where(u >= 0, self.b_user_[u], 0.0)
        b_i = np.where(i >= 0, self.b_item_[i], 0.0)
        return self.mu_ + b_u + b_i


class KNNRecommender:
    """User-based (kind="user") or item-based (kind="item") KNN collaborative filtering.

    k            number of neighbors used for each prediction
    similarity   "cosine"  cosine of the raw ratings, over the boxes both have filled
                 "pearson" same, after subtracting each user's (or item's) average rating
                 "msd"     1 / (1 + mean squared difference), over the boxes both have filled
    centering    "none", "mean" or "baseline" (see module docstring)
    shrinkage    similarity *= n_common / (n_common + shrinkage): pairs that share only a
                 few ratings get less weight, because their similarity is mostly luck. 0 = off.
    bias_reg     regularization for the "baseline" biases
    """

    def __init__(self, kind="user", k=20, similarity="cosine", centering="none",
                 shrinkage=0, bias_reg=10):
        assert kind in ("user", "item"), kind
        assert similarity in SIMILARITIES, similarity
        assert centering in CENTERINGS, centering
        self.kind, self.k, self.similarity = kind, k, similarity
        self.centering, self.shrinkage, self.bias_reg = centering, shrinkage, bias_reg

    # ------------------------------------------------------------------ fit
    def fit(self, ratings):
        matrix = build_matrix(ratings)                  # users x items, blanks = NaN
        if self.kind == "item":
            matrix = matrix.T                           # rows are now items
        self.rows_, self.cols_ = matrix.index, matrix.columns
        R = matrix.to_numpy(float)
        M = ~np.isnan(R)
        self.mask_ = M
        self.global_mean_ = R[M].mean()

        if self.centering == "none":
            base = np.zeros(R.shape)
        elif self.centering == "mean":
            base = np.repeat(np.nanmean(R, axis=1)[:, None], R.shape[1], axis=1)
        else:
            mu, b_row, b_col = fit_biases(R, M, self.bias_reg)
            base = mu + b_row[:, None] + b_col[None, :]
        self.base_ = base
        self.resid_ = np.where(M, R - base, 0.0)        # what neighbors contribute
        self.sim_ = self._similarity(R, M)
        return self

    def _similarity(self, R, M):
        Mf = M.astype(float)
        n_common = Mf @ Mf.T                            # boxes filled in both rows
        if self.similarity in ("cosine", "pearson"):
            X = R - np.nanmean(R, axis=1)[:, None] if self.similarity == "pearson" else R
            X = np.where(M, X, 0.0)
            sq = (X ** 2) @ Mf.T                        # sq[a, b]: a's squares over b's filled boxes
            denom = np.sqrt(sq * sq.T)
            S = np.divide(X @ X.T, denom, out=np.zeros_like(denom), where=denom > 0)
        else:
            X = np.where(M, R, 0.0)
            X2 = X ** 2
            sse = X2 @ Mf.T + Mf @ X2.T - 2 * X @ X.T   # squared differences over common boxes
            msd = np.divide(sse, n_common, out=np.zeros_like(sse), where=n_common > 0)
            S = 1.0 / (1.0 + msd)
        if self.shrinkage:
            S = S * n_common / (n_common + self.shrinkage)
        S[n_common == 0] = 0.0
        np.fill_diagonal(S, 0.0)                        # never your own neighbor
        return S

    # ------------------------------------------------------------------ predict
    def predict(self, pairs):
        if self.kind == "user":
            rows, cols = pairs["user_id"], pairs["item_id"]
        else:
            rows, cols = pairs["item_id"], pairs["user_id"]
        r_idx = self.rows_.get_indexer(rows)
        c_idx = self.cols_.get_indexer(cols)
        preds = np.full(len(pairs), np.nan)
        for n, (r, c) in enumerate(zip(r_idx, c_idx)):
            if r < 0 or c < 0:                          # unknown user/item: let evaluate() fall back
                continue
            cand = np.flatnonzero(self.mask_[:, c])     # rows that rated this column
            sims = self.sim_[r, cand]
            keep = sims > 0                             # self is excluded (similarity 0)
            cand, sims = cand[keep], sims[keep]
            if len(cand) > self.k:
                top = np.argpartition(-sims, self.k)[:self.k]
                cand, sims = cand[top], sims[top]
            if len(cand) == 0:
                # No usable neighbor: centered models fall back to their base, "none" returns
                # NaN so evaluate() counts it in Fallbacks.
                preds[n] = self.base_[r, c] if self.centering != "none" else np.nan
                continue
            preds[n] = self.base_[r, c] + sims @ self.resid_[cand, c] / sims.sum()
        return preds
