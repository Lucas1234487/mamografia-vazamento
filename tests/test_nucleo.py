"""Critérios de pronto do núcleo (EXERCICIOS.md). Ficam pulados até a função existir.

Estes testes só checam o contrato (formas, tipos, faixas). Eles não dizem como fazer.
"""
import numpy as np
import pandas as pd
import pytest

from mamografia import nucleo

torch = pytest.importorskip("torch")


def _ou_pula(f, *a, **kw):
    try:
        return f(*a, **kw)
    except NotImplementedError as e:
        pytest.skip(str(e))


@pytest.fixture
def df_imagens(tmp_path):
    from PIL import Image

    linhas = []
    for i in range(4):
        caminho = tmp_path / f"img{i}.jpg"
        Image.fromarray((np.random.rand(300, 200) * 255).astype("uint8")).save(caminho)
        linhas.append({"caminho_jpeg": str(caminho), "rotulo": i % 2, "paciente": f"P_0000{i}"})
    return pd.DataFrame(linhas)


def test_dataset_entrega_tensor_rotulo_e_paciente(df_imagens):
    ds = _ou_pula(nucleo.RecorteMamografia, df_imagens, _ou_pula(nucleo.transformacoes, False))
    assert len(ds) == 4
    x, y, pac = ds[1]
    assert isinstance(x, torch.Tensor) and x.shape == (3, 224, 224)
    assert x.dtype == torch.float32
    assert int(y) == 1 and pac == "P_00001"


def test_aumento_de_dados_so_no_treino(df_imagens):
    t_val = _ou_pula(nucleo.transformacoes, False)
    ds = _ou_pula(nucleo.RecorteMamografia, df_imagens, t_val)
    assert torch.equal(ds[0][0], ds[0][0])  # validação é determinística


def test_modelo_devolve_um_logit_por_imagem():
    m = _ou_pula(nucleo.criar_modelo, pre_treinado=False)
    m.eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 224, 224)).shape == (2, 1)


def test_avaliar_devolve_probabilidades(df_imagens):
    m = _ou_pula(nucleo.criar_modelo, pre_treinado=False)
    ds = _ou_pula(nucleo.RecorteMamografia, df_imagens, _ou_pula(nucleo.transformacoes, False))
    dl = torch.utils.data.DataLoader(ds, batch_size=2)
    y, p, pac = _ou_pula(nucleo.avaliar, m, dl, "cpu")
    assert len(y) == len(p) == len(pac) == 4
    assert np.all((p >= 0) & (p <= 1))
