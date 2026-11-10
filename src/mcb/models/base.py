from abc import ABC, abstractmethod

import numpy as np


class BaseClassifier(ABC):
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray): ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            f"{type(self).__name__} does not support predict_proba")


class BaseRegressor(ABC):
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray): ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...
