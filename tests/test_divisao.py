import numpy as np
import pandas as pd
import pytest

from mamografia.divisao import dividir_por_paciente, salvar_divisao


def _df_falso(n_pacientes=200, semente=0):
    """Vários achados por paciente, ~40% de pacientes com algo maligno."""
    rng = np.random.default_rng(semente)
    linhas = []
    for i in range(n_pacientes):
        pac = f"P_{i:05d}"
        maligno = rng.random() < 0.4
        for j in range(rng.integers(1, 4)):
            linhas.append({
                "paciente": pac,
                "tipo": "mass" if i % 2 else "calc",
                "rotulo": int(maligno and j == 0),
            })
    return pd.DataFrame(linhas)


def test_cada_paciente_fica_em_uma_particao_so():
    d = dividir_por_paciente(_df_falso(), frac_teste=0.2, frac_val=0.1, semente=42)
    assert set(d["particao"]) == {"treino", "val", "teste"}
    assert (d.groupby("paciente")["particao"].nunique() == 1).all()


def test_nao_perde_nem_duplica_linhas():
    df = _df_falso()
    d = dividir_por_paciente(df, semente=42)
    assert len(d) == len(df)


def test_mesma_semente_mesma_divisao_e_semente_diferente_muda():
    df = _df_falso()
    a = dividir_por_paciente(df, semente=42)
    b = dividir_por_paciente(df, semente=42)
    c = dividir_por_paciente(df, semente=7)
    pd.testing.assert_frame_equal(a, b)
    assert not a["particao"].equals(c["particao"])


def test_proporcao_de_pacientes_aproximada():
    d = dividir_por_paciente(_df_falso(400), frac_teste=0.2, frac_val=0.1, semente=1)
    por_pac = d.groupby("paciente")["particao"].first().value_counts(normalize=True)
    assert por_pac["teste"] == pytest.approx(0.2, abs=0.03)
    assert por_pac["val"] == pytest.approx(0.1, abs=0.03)


def test_estratifica_pela_presenca_de_maligno_no_paciente():
    d = dividir_por_paciente(_df_falso(400), frac_teste=0.2, frac_val=0.1, semente=1)
    pac = d.groupby("paciente").agg(part=("particao", "first"), mal=("rotulo", "max"))
    taxa = pac.groupby("part")["mal"].mean()
    assert taxa.max() - taxa.min() < 0.05


def test_sem_validacao():
    d = dividir_por_paciente(_df_falso(), frac_teste=0.25, frac_val=0.0, semente=3)
    assert set(d["particao"]) == {"treino", "teste"}


def test_fracoes_invalidas_dao_erro():
    with pytest.raises(ValueError):
        dividir_por_paciente(_df_falso(), frac_teste=0.7, frac_val=0.4)


def test_salva_csv_e_relê_igual(tmp_path):
    d = dividir_por_paciente(_df_falso(), semente=42)
    caminho = salvar_divisao(d, tmp_path / "divisao.csv")
    lido = pd.read_csv(caminho)
    assert list(lido.columns)[:2] == ["paciente", "particao"]
    assert len(lido) == d["paciente"].nunique()
    assert lido["paciente"].is_unique
