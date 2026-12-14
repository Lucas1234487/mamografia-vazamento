"""Métricas com intervalo de confiança: AUC, sensibilidade e especificidade.

Convenção: rotulo 1 = maligno. Uma probabilidade p >= limiar conta como "o modelo disse maligno".
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


def auc(y: Sequence[int], p: Sequence[float]) -> float:
    """Área sob a curva ROC. Precisa ter as duas classes em y."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        raise ValueError("AUC precisa de casos benignos e malignos")
    return float(roc_auc_score(y, np.asarray(p, dtype=float)))


def sensibilidade_especificidade(y, p, limiar: float) -> tuple[float, float]:
    """Sensibilidade (acertos entre malignos) e especificidade (acertos entre benignos)."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p, dtype=float) >= limiar).astype(int)
    pos, neg = y == 1, y == 0
    sens = float((pred[pos] == 1).mean()) if pos.any() else float("nan")
    esp = float((pred[neg] == 0).mean()) if neg.any() else float("nan")
    return sens, esp


def limiar_para_sensibilidade(y, p, alvo: float = 0.9) -> float:
    """Maior limiar que ainda alcança a sensibilidade alvo. Escolha isso na VALIDAÇÃO, nunca no teste."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    for lim in np.sort(np.unique(p))[::-1]:
        if sensibilidade_especificidade(y, p, lim)[0] >= alvo:
            return float(lim)
    return float(p.min())


def intervalo_bootstrap(
    y,
    p,
    metrica: Callable[[np.ndarray, np.ndarray], float],
    n: int = 2000,
    confianca: float = 0.95,
    semente: int = 42,
    grupos=None,
) -> tuple[float, float, float]:
    """(valor, limite inferior, limite superior) por bootstrap de percentis.

    Com `grupos` (id do paciente de cada linha), sorteia pacientes inteiros com reposição.
    Isso importa porque lesões do mesmo paciente não são independentes.
    Reamostras sem as duas classes são descartadas quando a métrica falha nelas.
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    valor = float(metrica(y, p))
    rng = np.random.default_rng(semente)

    if grupos is None:
        indices_por_grupo = [np.array([i]) for i in range(len(y))]
    else:
        grupos = np.asarray(grupos)
        _, inverso = np.unique(grupos, return_inverse=True)
        indices_por_grupo = [np.flatnonzero(inverso == g) for g in range(inverso.max() + 1)]
    k = len(indices_por_grupo)

    valores = []
    for _ in range(n):
        escolhidos = rng.integers(0, k, k)
        idx = np.concatenate([indices_por_grupo[g] for g in escolhidos])
        try:
            v = metrica(y[idx], p[idx])
        except ValueError:
            continue
        if not np.isnan(v):
            valores.append(v)
    if not valores:
        raise ValueError("nenhuma reamostra válida no bootstrap")

    alfa = (1 - confianca) / 2
    baixo, alto = np.quantile(valores, [alfa, 1 - alfa])
    return valor, float(baixo), float(alto)


def resumo(y, p, limiar: float, n: int = 2000, semente: int = 42, grupos=None) -> dict:
    """AUC, sensibilidade e especificidade, cada uma como (valor, IC inferior, IC superior)."""
    sens = lambda yy, pp: sensibilidade_especificidade(yy, pp, limiar)[0]  # noqa: E731
    esp = lambda yy, pp: sensibilidade_especificidade(yy, pp, limiar)[1]  # noqa: E731
    kw = dict(n=n, semente=semente, grupos=grupos)
    return {
        "auc": intervalo_bootstrap(y, p, auc, **kw),
        "sensibilidade": intervalo_bootstrap(y, p, sens, **kw),
        "especificidade": intervalo_bootstrap(y, p, esp, **kw),
        "limiar": float(limiar),
        "n": int(len(np.asarray(y))),
    }
