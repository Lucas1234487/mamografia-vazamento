"""Experimento A (oficial), A' (oficial sem vazamento) e B (por paciente): montagem e fumaça em CPU."""
import json

import pandas as pd
import pytest

pytest.importorskip("torch")

from mamografia.auditoria import carregar_descricoes  # noqa: E402
from mamografia.experimento import Config, montar_condicoes, rodar_experimento  # noqa: E402
from tests.sintetico import criar_kaggle_falso  # noqa: E402


@pytest.fixture
def kaggle(tmp_path):
    return criar_kaggle_falso(tmp_path / "kaggle", n_pacientes=60)


def test_condicoes_tem_os_conjuntos_certos(kaggle):
    df = carregar_descricoes(kaggle / "csv")
    c = montar_condicoes(df, semente=42)
    assert set(c) == {"A_oficial", "A_oficial_limpo", "B_por_paciente"}

    tr, va, te = c["A_oficial"]
    assert set(tr["conjunto_oficial"]) == {"treino"} and set(va["conjunto_oficial"]) == {"treino"}
    assert set(te["conjunto_oficial"]) == {"teste"}
    assert not set(tr["paciente"]) & set(va["paciente"])
    # A tem vazamento de propósito (pacientes 0 e 1 da fixture)
    assert set(tr["paciente"]) & set(te["paciente"]) == {"P_00000", "P_00001"}

    tr2, va2, te2 = c["A_oficial_limpo"]
    pd.testing.assert_frame_equal(tr, tr2)
    pd.testing.assert_frame_equal(va, va2)
    assert not set(tr2["paciente"]) & set(te2["paciente"])
    assert len(te2) < len(te)

    trb, vab, teb = c["B_por_paciente"]
    assert len(trb) + len(vab) + len(teb) == len(df)
    for a, b in [(trb, vab), (trb, teb), (vab, teb)]:
        assert not set(a["paciente"]) & set(b["paciente"])


def test_condicao_b_pode_vir_de_um_csv_de_divisao(kaggle, tmp_path):
    from mamografia.divisao import dividir_por_paciente, salvar_divisao

    df = carregar_descricoes(kaggle / "csv")
    arq = salvar_divisao(dividir_por_paciente(df, semente=7), tmp_path / "div.csv")
    div = pd.read_csv(arq)
    _, _, teb = montar_condicoes(df, semente=42, divisao=div)["B_por_paciente"]
    assert set(teb["paciente"]) == set(div.loc[div["particao"] == "teste", "paciente"])


def test_fumaca_cpu_gera_csv_json_e_grafico(kaggle, tmp_path):
    saida = tmp_path / "saida"
    cfg = Config(epocas=1, sementes=[0], tamanho=32, lote=8, pre_treinado=False,
                 n_bootstrap=50, num_workers=0, dispositivo="cpu")
    tabela = rodar_experimento(kaggle, saida, cfg)

    assert set(tabela["condicao"]) == {"A_oficial", "A_oficial_limpo", "B_por_paciente"}
    for col in ["auc", "auc_ic_inf", "auc_ic_sup", "sensibilidade", "especificidade", "limiar", "semente"]:
        assert col in tabela.columns
    assert (saida / "resultados.csv").exists()
    resumo = json.loads((saida / "resumo.json").read_text(encoding="utf-8"))
    assert "auditoria" in resumo and "condicoes" in resumo
    assert (saida / "grafico_auc.png").stat().st_size > 1000
    assert (saida / "predicoes.csv").exists()
