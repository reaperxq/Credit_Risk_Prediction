from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

class CatModel(ClassifierMixin, BaseEstimator):
    def fit(self, x, y):
        self.model_ = CatBoostClassifier(iterations=200,depth=5,verbose=False,random_seed=42,thread_count=2,auto_class_weights='Balanced',allow_writing_files=False)
        self.model_.fit(x,y)
        self.classes_ = self.model_.classes_
        return self
    def predict(self,x):
        return self.model_.predict(x).ravel()
    def predict_proba(self,x):
        return self.model_.predict_proba(x)
