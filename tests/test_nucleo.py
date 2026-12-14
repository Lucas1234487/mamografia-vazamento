"""Testes do núcleo: mapeamento para JPEG, Dataset, transformações, rede e treino (CPU, dados sintéticos)."""
import os

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from mamografia import nucleo  # noqa: E402
from mamografia.auditoria import carregar_descricoes  # noqa: E402
from tests.sintetico import criar_kaggle_falso  # noqa: E402


@pytest.fixture
def kaggle(tmp_path):
    return criar_kaggle_falso(tmp_path / "kaggle", n_pacientes=20)


@pytest.fixture
def df_mapeado(kaggle):
    df = carregar_descricoes(kaggle / "csv")
    return nucleo.mapear_jpeg(df, kaggle)


# ---------- mapear_jpeg ----------

def test_mapear_jpeg_acha_um_arquivo_existente_por_linha(df_mapeado):
    assert df_mapeado["caminho_jpeg"].notna().all()
    assert all(os.path.exists(c) for c in df_mapeado["caminho_jpeg"])


def test_mapear_jpeg_escolhe_o_recorte_e_nao_a_mascara(df_mapeado):
    from PIL import Image

    # na fixture o recorte é 2-1.jpg e a máscara 1-2.jpg, na mesma pasta
    assert df_mapeado["caminho_jpeg"].str.endswith("2-1.jpg").all()
    for c in df_mapeado["caminho_jpeg"]:
        a = np.asarray(Image.open(c).convert("L"))
        assert ((a < 20) | (a > 235)).mean() < 0.9, f"{c} parece máscara"


def test_mapear_jpeg_usa_dicom_info_quando_existe(tmp_path):
    raiz = criar_kaggle_falso(tmp_path / "k2", n_pacientes=10, com_dicom_info=True)
    df = nucleo.mapear_jpeg(carregar_descricoes(raiz / "csv"), raiz)
    assert df["caminho_jpeg"].str.endswith("2-1.jpg").all()


def test_mapear_jpeg_imagem_inteira(kaggle):
    df = nucleo.mapear_jpeg(carregar_descricoes(kaggle / "csv"), kaggle, coluna="image file path")
    assert df["caminho_jpeg"].str.endswith("1-1.jpg").all()


def test_mapear_jpeg_sem_arquivo_fica_vazio(kaggle):
    df = carregar_descricoes(kaggle / "csv")
    df.loc[0, "cropped image file path"] = "X/1/9.9.9.inexistente/000000.dcm"
    out = nucleo.mapear_jpeg(df, kaggle)
    assert pd.isna(out.loc[0, "caminho_jpeg"])
    assert out["caminho_jpeg"].notna().sum() == len(df) - 1


# ---------- Dataset e transformações ----------

def test_dataset_entrega_tensor_rotulo_e_paciente(df_mapeado):
    ds = nucleo.RecorteMamografia(df_mapeado, nucleo.transformacoes(False, tamanho=64))
    assert len(ds) == len(df_mapeado)
    x, y, pac = ds[1]
    assert isinstance(x, torch.Tensor) and x.shape == (3, 64, 64)
    assert x.dtype == torch.float32
    assert float(y) == df_mapeado.iloc[1]["rotulo"]
    assert pac == df_mapeado.iloc[1]["paciente"]


def test_validacao_e_deterministica_e_treino_varia(df_mapeado):
    ds_val = nucleo.RecorteMamografia(df_mapeado, nucleo.transformacoes(False, tamanho=64))
    assert torch.equal(ds_val[0][0], ds_val[0][0])
    torch.manual_seed(0)
    ds_tr = nucleo.RecorteMamografia(df_mapeado, nucleo.transformacoes(True, tamanho=64))
    assert any(not torch.equal(ds_tr[0][0], ds_tr[0][0]) for _ in range(10))


# ---------- rede ----------

def test_modelo_devolve_um_logit_por_imagem():
    m = nucleo.criar_modelo(pre_treinado=False).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 64, 64)).shape == (2, 1)


# ---------- treino ----------

def _carregadores(df, tamanho=32, lote=8):
    ds_tr = nucleo.RecorteMamografia(df, nucleo.transformacoes(False, tamanho))
    ds_va = nucleo.RecorteMamografia(df, nucleo.transformacoes(False, tamanho))
    dl = torch.utils.data.DataLoader
    return dl(ds_tr, batch_size=lote, shuffle=True), dl(ds_va, batch_size=lote)


def test_avaliar_devolve_probabilidades(df_mapeado):
    m = nucleo.criar_modelo(pre_treinado=False)
    _, dl = _carregadores(df_mapeado)
    y, p, pac = nucleo.avaliar(m, dl, "cpu")
    assert len(y) == len(p) == len(pac) == len(df_mapeado)
    assert np.all((p >= 0) & (p <= 1))
    assert set(np.unique(y)) <= {0, 1}


def test_treino_decora_poucas_imagens(df_mapeado):
    # se a rede não consegue decorar 20 imagens, tem erro no laço
    nucleo.semear(0)
    m = nucleo.criar_modelo(pre_treinado=False)
    dl_tr, _ = _carregadores(df_mapeado)
    otim = torch.optim.Adam(m.parameters(), lr=1e-3)
    perda = torch.nn.BCEWithLogitsLoss()
    perdas = [nucleo.treinar_uma_epoca(m, dl_tr, otim, perda, "cpu") for _ in range(15)]
    assert perdas[-1] < perdas[0] * 0.5


def test_treinar_guarda_melhor_modelo_e_historico(df_mapeado, tmp_path):
    nucleo.semear(0)
    m = nucleo.criar_modelo(pre_treinado=False)
    dl_tr, dl_va = _carregadores(df_mapeado)
    caminho = tmp_path / "melhor.pt"
    h = nucleo.treinar(m, dl_tr, dl_va, epocas=3, dispositivo="cpu", caminho_melhor=str(caminho), paciencia=5)
    assert caminho.exists()
    assert len(h["perda_treino"]) == len(h["auc_val"]) == 3
    assert h["melhor_auc"] == max(h["auc_val"])
    assert h["melhor_epoca"] == int(np.argmax(h["auc_val"])) + 1


def test_parada_antecipada(df_mapeado, tmp_path, monkeypatch):
    # AUC de validação travada em 0.5: melhora na época 1 e nunca mais
    monkeypatch.setattr(nucleo, "auc", lambda y, p: 0.5)
    m = nucleo.criar_modelo(pre_treinado=False)
    dl_tr, dl_va = _carregadores(df_mapeado)
    h = nucleo.treinar(m, dl_tr, dl_va, epocas=50, dispositivo="cpu",
                       caminho_melhor=str(tmp_path / "m.pt"), paciencia=2)
    assert len(h["auc_val"]) == 3
    assert h["melhor_epoca"] == 1
