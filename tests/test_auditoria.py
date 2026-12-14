import pytest

from mamografia.auditoria import (
    auditar,
    carregar_descricoes,
    extrair_paciente,
    teste_oficial_sem_vazamento,
)


@pytest.mark.parametrize("texto,esperado", [
    ("P_00016", "P_00016"),
    ("Mass-Training_P_00016_LEFT_CC/1.3.6/000000.dcm", "P_00016"),
    ("Calc-Test_P_01234_RIGHT_MLO_1/abc/000001.dcm", "P_01234"),
])
def test_extrai_id_do_paciente(texto, esperado):
    assert extrair_paciente(texto) == esperado


def test_extrair_paciente_sem_id_da_erro():
    with pytest.raises(ValueError):
        extrair_paciente("sem paciente aqui")


def test_carrega_os_quatro_csvs_com_colunas_padronizadas(pasta_csv):
    df = carregar_descricoes(pasta_csv)
    assert len(df) == 9
    for col in ["paciente", "imagem", "tipo", "conjunto_oficial", "rotulo", "patologia"]:
        assert col in df.columns
    assert set(df["tipo"]) == {"mass", "calc"}
    assert set(df["conjunto_oficial"]) == {"treino", "teste"}


def test_rotulo_maligno_1_e_benigno_0(pasta_csv):
    df = carregar_descricoes(pasta_csv)
    # BENIGN_WITHOUT_CALLBACK também é benigno
    assert dict(zip(df["patologia"], df["rotulo"])) == {
        "MALIGNANT": 1, "BENIGN": 0, "BENIGN_WITHOUT_CALLBACK": 0,
    }


def test_imagem_identifica_paciente_lado_e_vista(pasta_csv):
    df = carregar_descricoes(pasta_csv)
    assert "P_00003_LEFT_MLO" in set(df["imagem"])


def test_carregar_sem_arquivo_da_erro(tmp_path):
    with pytest.raises(FileNotFoundError):
        carregar_descricoes(tmp_path)


def test_auditoria_conta_pacientes_e_imagens_em_comum(pasta_csv):
    r = auditar(carregar_descricoes(pasta_csv))
    assert r["pacientes_treino"] == 5
    assert r["pacientes_teste"] == 4
    assert r["pacientes_em_comum"] == 2
    assert r["lista_pacientes_em_comum"] == ["P_00003", "P_00006"]
    assert r["imagens_em_comum"] == 1
    # lesões do teste oficial que pertencem a pacientes que também estão no treino
    assert r["lesoes_teste_de_pacientes_em_comum"] == 2
    assert r["lesoes_teste"] == 4


def test_auditoria_por_tipo(pasta_csv):
    df = carregar_descricoes(pasta_csv)
    assert auditar(df, tipo="mass")["pacientes_em_comum"] == 1
    assert auditar(df, tipo="calc")["pacientes_em_comum"] == 1


def test_teste_oficial_sem_vazamento_remove_pacientes_do_treino(pasta_csv):
    limpo = teste_oficial_sem_vazamento(carregar_descricoes(pasta_csv))
    assert set(limpo["paciente"]) == {"P_00004", "P_00007"}
    assert set(limpo["conjunto_oficial"]) == {"teste"}
