import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import johnsonsu

# Queremos: mean=mu, sd=sigma, skew=skew_target, kurt=kurt_target (total, não-excess)
def fit_johnson_su(mu, sigma, skew_target, kurt_target, a0=1.0, b0=1.0):
    """
    Ajusta uma Johnson SU para bater nos 4 momentos (mu, sigma, skew, kurt total).
    Retorna dict com parâmetros (a, b, loc, scale) e momentos atingidos.
    """
    # SciPy retorna kurtosis EXCESS (Fisher). Convertemos alvo para excess.
    kurt_excess_target = kurt_target - 3.0

    # Variáveis de otimização: a, b (formas). loc e scale ajustaremos analiticamente
    # para atingir mean e sd desejados, dado a,b (via fórmulas dos momentos).
    def pack(a, b): 
        return np.array([a, b], dtype=float)

    def unpack(x):
        a, b = x
        # restringe b>0 usando transformação softplus se quiseres.
        return a, b

    # Dado a,b escolhe loc, scale para bater mean e sd exatos
    def calibrate_loc_scale(a, b, mu_target, sigma_target):
        m, v = johnsonsu.stats(a, b, moments='mv')  # mean e var "padrão" com loc=0, scale=1
        std0 = np.sqrt(v)
        # Escala e translação para bater mean/sd alvos:
        scale = sigma_target / std0
        loc   = mu_target - scale * m
        return loc, scale

    def objective(x):
        a, b = unpack(x)
        if b <= 0:
            return 1e6  # penaliza b <= 0
        loc, scale = calibrate_loc_scale(a, b, mu, sigma)
        # skew e kurt EXCESS para estes params
        _, _, skew_val, kurt_excess_val = johnsonsu.stats(a, b, loc=loc, scale=scale, moments='mvsk')
        # erro quadrático em skew e kurtosis-excess
        return (float(skew_val) - skew_target)**2 + (float(kurt_excess_val) - (kurt_excess_target))**2

    x0 = pack(a0, abs(b0))
    res = minimize(objective, x0, method='Nelder-Mead', options={'xatol':1e-10, 'fatol':1e-10, 'maxiter':10000})
    a_hat, b_hat = unpack(res.x)
    b_hat = abs(b_hat)
    loc_hat, scale_hat = calibrate_loc_scale(a_hat, b_hat, mu, sigma)
    # momentos atingidos:
    m, v, s, k_ex = johnsonsu.stats(a_hat, b_hat, loc=loc_hat, scale=scale_hat, moments='mvsk')
    out = {
        'a': float(a_hat),
        'b': float(b_hat),
        'loc': float(loc_hat),
        'scale': float(scale_hat),
        'mean': float(m),
        'std': float(np.sqrt(v)),
        'skew_achieved': float(s),
        'kurt_achieved': float(k_ex + 3.0),  # total
        'success': bool(res.success),
        'nit': int(res.nit),
        'fun': float(res.fun),
    }
    return out

# ---------- Exemplo de uso ----------
mu = 0.0
sigma = 1.0
skew = 0.00001
kurt = 5   # kurtosis total (3 = normal). Aqui pedimos caudas mais pesadas que a normal.

params = fit_johnson_su(mu, sigma, skew, kurt, a0=0.5, b0=1.0)
print(params)

# Plot da pdf com os parâmetros encontrados
x = np.linspace(mu - 4*sigma, mu + 4*sigma, 10000)
pdf = johnsonsu.pdf(x, params['a'], params['b'], loc=params['loc'], scale=params['scale'])

plt.figure()
plt.plot(x, pdf, label=f"Johnson SU\nskew≈{params['skew_achieved']:.3f}, kurt≈{params['kurt_achieved']:.3f}")
plt
plt.title("PDF com skew e kurtosis alvos (Johnson SU)")
plt.xlabel("x"); plt.ylabel("f(x)")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.show()

cdf = np.cumsum(pdf) / sum(pdf)

ex2 = sum(x**2 * pdf) / sum(pdf)
ex3 = sum(x**3 * pdf) / sum(pdf)
ex4 = sum(x**4 * pdf) / sum(pdf)

mean = sum(x*pdf) / sum(pdf)
std = (ex2 - mean**2)**0.5
skew_ = (ex3 - 3 * mean * std**2 - mean**3) / std**3
kurt_ = (ex4 - 4*mean*ex3 + 6 * mean**2 * ex2 - 3 * mean**4) / std**4

