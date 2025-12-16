import unittest
import numpy as np
from truncated_svd_recommender import TruncatedSVDRecommender


class TestTruncatedSVDRecommender(unittest.TestCase):
    
    def test_init(self):
        """Test model initialization."""
        model = TruncatedSVDRecommender(n_components=3)
        self.assertEqual(model.n_components, 3)

    def test_fit(self):
        model = TruncatedSVDRecommender(n_components=2)
        X = np.random.rand(10, 5)
        
        # Should not raise any exceptions
        model.fit(X)

    def test_predict(self):
        model = TruncatedSVDRecommender(n_components=2)
        X = np.random.rand(10, 5)
        
        model.fit(X)
        result = model.predict(X)
        
        # Check output shape matches input
        self.assertEqual(result.shape, X.shape)

    def test_predict_different_data(self):
        model = TruncatedSVDRecommender(n_components=2)
        X_train = np.random.rand(10, 5)
        X_test = np.random.rand(5, 5)
        
        model.fit(X_train)
        result = model.predict(X_test)
        
        self.assertEqual(result.shape, X_test.shape)


if __name__ == '__main__':
    unittest.main()
