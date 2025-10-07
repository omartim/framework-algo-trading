import numpy as np


from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

class Regression:
    
    def PCA(X, alpha=0.9):
        X = X if isinstance(X, np.ndarray) else X.to_numpy()

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        
        var_explained, k = 0.0, 0
        while var_explained < alpha:
            k += 1
            pca = PCA(n_components=k)
            var_explained = pca.explained_variance_ratio_.cumsum()[-1]
            
        pca = PCA(n_components=k).fit(Xs)

        def transform_fn(X):
            X = X if isinstance(X, np.ndarray) else X.to_numpy()
            Xs = scaler.transform(X)
            return pca.transform(Xs)
        
        return transform_fn
    
    
    def OLS(X, y, fit_intercept=True):

        X = X if isinstance(X, np.ndarray) else X.to_numpy()
        y = y if isinstance(y, np.ndarray) else y.to_numpy()
        n = X.shape[0]
    
        if fit_intercept:
            X_design = np.column_stack([np.ones(n), X])
        else:
            X_design = X
    

        coef = np.linalg.lstsq(X_design, y, rcond=None)[0]
        return {'intercept': coef[0], 'beta': coef[1:]} if fit_intercept else {'intercept': None, 'beta': coef}
    
                
    def RidgeRegression(X, y, alpha=1.0, fit_intercept=True, standardize=True):

        X = X if isinstance(X, np.ndarray) else X.to_numpy()
        y = y if isinstance(y, np.ndarray) else np.asarray(y)
    
        if standardize:
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
        else:
            Xs = X
            
        ridge = Ridge(alpha=alpha, fit_intercept=fit_intercept)
        ridge.fit(Xs, y)
    
        return {'intercept': ridge.intercept_, 'beta': ridge.coef_} if fit_intercept else {'intercept': None, 'beta': ridge.coef_}
    

            
np.random.seed(100)
X = np.random.normal(size=[1000, 20])
y = np.random.normal(size=1000) + 5
        
study = Regression
#ols = study.OLS(X, y, fit_intercept=False)
ridge = study.RidgeRegression(X, y)
