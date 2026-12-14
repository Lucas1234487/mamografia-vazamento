import numpy as np
import pytest

from mamografia.metricas import (
    auc,
    intervalo_bootstrap,
    limiar_para_sensibilidade,
    resumo,
    sensibilidade_especificidade,
)


def test_auc_perfeita_aleatoria_e_invertida():
    y = [0, 0, 1, 1]
    assert auc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auc(y, [0.5, 0.5, 0.5, 0.5]) == 0.5


def test_auc_caso_conhecido():
    # pares (pos, neg): (0.35>0.1) (0.35<0.4) (0.8>0.1) (0.8>0.4) -> 3/4
    assert auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)


def test_auc_com_uma_classe_so_da_erro():
    with pytest.raises(ValueError):
        auc([1, 1, 1], [0.2, 0.5, 0.9])


def test_sensibilidade_especificidade_com_limiar():
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    p = [0.9, 0.8, 0.6, 0.3, 0.7, 0.2, 0.1, 0.4]
    sens, esp = sensibilidade_especificidade(y, p, limiar=0.5)
    assert sens == pytest.approx(3 / 4)
    assert esp == pytest.approx(3 / 4)
    # limiar é inclusivo: p >= limiar conta como maligno
    sens, esp = sensibilidade_especificidade(y, p, limiar=0.3)
    assert sens == 1.0
    assert esp == pytest.approx(2 / 4)


def test_limiar_para_sensibilidade_alvo():
    y = [1, 1, 1, 1, 0, 0, 0, 0]
    p = [0.9, 0.8, 0.6, 0.3, 0.7, 0.2, 0.1, 0.4]
    lim = limiar_para_sensibilidade(y, p, alvo=0.75)
    assert lim == pytest.approx(0.6)
    sens, _ = sensibilidade_especificidade(y, p, lim)
    assert sens >= 0.75


def test_bootstrap_reprodutivel_e_contem_o_valor():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    a = intervalo_bootstrap(y, p, auc, n=500, semente=42)
    b = intervalo_bootstrap(y, p, auc, n=500, semente=42)
    assert a == b
    valor, baixo, alto = a
    assert valor == pytest.approx(auc(y, p))
    assert baixo < valor < alto
    assert 0 <= baixo and alto <= 1


def test_bootstrap_por_paciente_e_mais_largo_quando_ha_correlacao():
    # cada paciente repete o mesmo achado 10 vezes: o bootstrap por linha
    # finge ter 10x mais dados e dá um intervalo estreito demais
    rng = np.random.default_rng(1)
    y1 = rng.integers(0, 2, 40)
    p1 = np.clip(y1 * 0.2 + rng.random(40) * 0.8, 0, 1)
    y, p = np.repeat(y1, 10), np.repeat(p1, 10)
    grupos = np.repeat(np.arange(40), 10)
    _, b1, a1 = intervalo_bootstrap(y, p, auc, n=500, semente=0)
    _, b2, a2 = intervalo_bootstrap(y, p, auc, n=500, semente=0, grupos=grupos)
    assert (a2 - b2) > (a1 - b1) * 1.5


def test_bootstrap_aceita_metrica_com_limiar():
    y = np.array([1, 0] * 50)
    p = np.where(y == 1, 0.8, 0.2)
    sens = lambda yy, pp: sensibilidade_especificidade(yy, pp, 0.5)[0]  # noqa: E731
    assert intervalo_bootstrap(y, p, sens, n=200, semente=0) == (1.0, 1.0, 1.0)


def test_resumo_traz_tudo_com_intervalo():
    y = np.array([1, 0] * 50)
    p = np.where(y == 1, 0.7, 0.3)
    r = resumo(y, p, limiar=0.5, n=200, semente=0)
    assert set(r) == {"auc", "sensibilidade", "especificidade", "limiar", "n"}
    assert r["auc"] == (1.0, 1.0, 1.0)
    assert r["n"] == 100
