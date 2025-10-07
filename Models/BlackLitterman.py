''' falta acabar a funçao delta '''
from abc import ABC, abstractmethod
import numpy as np

''' inputs:  
assets_price: array T*n, sendo T o nº de dias e n o nº de assets
market_price: array T*1, preços do mercado
r: risk-free rate
'''

class BlackLitterman(ABC):
    
    def __init__(self, assets_price, market_price, r):
        T = len(market_price)
        assets_lrets = self.get_lrets(assets_price)
        
        cov = self.get_covariance(assets_lrets)

        pi = self.get_pi(assets_lrets, market_price, r, T)
        tau = self.get_tau(T)
        omega = self.get_omega(tau, cov)
        P, Q = self.get_P_Q()
        x = self.get_x(cov, pi, tau, omega, P, Q)
        return x
    
    def get_annualized_market_return(hist_market, T):
        total_return = hist_market[-1] / hist_market[0]
        num_years = T / 252
        return total_return**(1/num_years) - 1
    
    def get_lrets(matrix):
        return np.diff(np.log(matrix), axis=0)
        
    def get_delta():
        return
    
    def get_covariance(lrets):
        return np.cov(lrets, rowvar=False)
    
    def get_pi(self, Ri, market_price, r, T):
        er_m = self.get_annualized_market_return(market_price, T)
        Rm = self.get_lrets(market_price)
        
        cov = np.sum((Ri - Ri.mean(axis=0)) * (Rm - Rm.mean()), axis=0) / (len(Rm)-1)
        var = np.var(Rm, ddof=1)
        Beta = cov / var      
        return Beta * (er_m - r)
    
    def get_tau(T):
        return float(1/T)
    
    def get_omega(P, tau, cov):
        return np.diag(np.diag(P @ (tau * cov) @ P.T))
    
    def get_x(cov, pi, tau, omega, P, Q):
        
        # Σ_BL = Σ + [ (τΣ)^(-1) + P' Ω^(-1) P ]^(-1)
        tSigma = tau * cov
        inv_term = np.linalg.inv(np.linalg.inv(tSigma) + P.T @ np.linalg.inv(omega) @ P)
    
        # μ_BL = π + τ Σ P' [ P (τΣ) P' + Ω ]^(-1) [ Q - P π ]
        middle = np.linalg.solve(P @ tSigma @ P.T + omega, Q - P @ pi)
        mu_bl = pi + tSigma @ P.T @ middle  # (τΣ) P' (...)  — multiplicação feita como tSigma @ P.T
    
        # x = (δ Σ_BL)^(-1) μ_BL   (equivals to (1/δ) Σ_BL^(-1) μ_BL)
        x = np.linalg.solve(cov + inv_term, mu_bl)
        return x / np.sum(x)
    
    @abstractmethod
    def get_P_Q(self, rules):
        ...

    

