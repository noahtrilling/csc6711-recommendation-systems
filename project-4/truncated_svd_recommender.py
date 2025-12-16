from sklearn.decomposition import TruncatedSVD

class TruncatedSVDRecommender:
    def __init__(self, n_components, center=True):
        self.n_components = n_components
        self.model = TruncatedSVD(n_components=n_components)
        self.center = center

    def fit(self, X):
        self.model.fit(X)

    def predict(self, X):
        transformed = self.model.transform(X)
        reconstructed = self.model.inverse_transform(transformed)
        return reconstructed
