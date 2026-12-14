"""Núcleo do modelo: do CSV ao JPEG, Dataset, rede (ResNet18) e laço de treino.

Escrito com apoio de IA (ver README). Cada escolha está explicada em GUIA-DEFESA.md.
"""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import models
from torchvision import transforms as T

from mamografia.metricas import auc

# Médias e desvios do ImageNet: a ResNet pré-treinada espera a entrada normalizada assim.
MEDIA = [0.485, 0.456, 0.406]
DESVIO = [0.229, 0.224, 0.225]

DESCRICAO_SERIE = {
    "cropped image file path": "cropped",
    "image file path": "full mammogram",
    "ROI mask file path": "roi mask",
}


def semear(semente: int) -> None:
    """Fixa as sementes de Python, NumPy e PyTorch para o treino ser reproduzível."""
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)


# ---------------------------------------------------------------- CSV -> JPEG

def _serie_do_caminho(caminho: str) -> str | None:
    """Os caminhos do CSV são <pasta>/<StudyUID>/<SeriesUID>/<arquivo>.dcm; a pasta do JPEG é o SeriesUID."""
    partes = str(caminho).strip().replace("\\", "/").split("/")
    return partes[2] if len(partes) >= 4 else None


def _e_binaria(caminho: Path) -> bool:
    """Máscara de ROI é preto e branco; recorte e mamografia têm tons de cinza."""
    # o JPEG borra as bordas, então contar valores únicos não serve: olhamos quanto da imagem
    # está perto do preto puro ou do branco puro
    with Image.open(caminho) as im:
        im = im.convert("L")
        im.thumbnail((256, 256))
        a = np.asarray(im)
    return float(((a < 20) | (a > 235)).mean()) > 0.9


def _indice_dicom_info(pasta_kaggle: Path) -> dict | None:
    """{(SeriesUID, tipo de série) -> caminho do jpg} a partir de csv/dicom_info.csv, se existir."""
    arq = pasta_kaggle / "csv" / "dicom_info.csv"
    if not arq.exists():
        return None
    info = pd.read_csv(arq, dtype=str)
    colunas = {"image_path", "SeriesInstanceUID", "SeriesDescription"}
    if not colunas <= set(info.columns):
        return None
    indice = {}
    for _, r in info.dropna(subset=list(colunas)).iterrows():
        # image_path vem como CBIS-DDSM/jpeg/<uid>/<arquivo>.jpg; guardamos só jpeg/<uid>/<arquivo>
        rel = r["image_path"].replace("\\", "/")
        rel = rel[rel.index("jpeg/"):] if "jpeg/" in rel else rel
        indice[(r["SeriesInstanceUID"], r["SeriesDescription"].strip().lower())] = pasta_kaggle / rel
    return indice


def mapear_jpeg(df: pd.DataFrame, pasta_kaggle: str | Path, coluna: str = "cropped image file path") -> pd.DataFrame:
    """Devolve uma cópia de df com 'caminho_jpeg'. Linhas sem imagem ficam com NaN (o chamador decide o que fazer)."""
    pasta_kaggle = Path(pasta_kaggle)
    indice = _indice_dicom_info(pasta_kaggle)
    alvo = DESCRICAO_SERIE.get(coluna, "")
    quer_mascara = coluna == "ROI mask file path"

    caminhos = []
    for valor in df[coluna]:
        serie = _serie_do_caminho(valor)
        achado = None
        if serie and indice is not None:
            for (uid, desc), cam in indice.items():
                if uid == serie and desc.startswith(alvo) and cam.exists():
                    achado = cam
                    break
        if achado is None and serie:
            pasta = pasta_kaggle / "jpeg" / serie
            arquivos = sorted(pasta.glob("*.jpg")) if pasta.is_dir() else []
            if len(arquivos) == 1:
                achado = arquivos[0]
            elif arquivos:
                certos = [a for a in arquivos if _e_binaria(a) == quer_mascara]
                achado = certos[0] if certos else None
        caminhos.append(str(achado) if achado is not None else np.nan)

    saida = df.copy()
    saida["caminho_jpeg"] = caminhos
    return saida


# ---------------------------------------------------------------- Dataset

class RecorteMamografia(Dataset):
    """Uma amostra = (imagem 3xHxW float32, rotulo float32 0/1, id do paciente)."""

    def __init__(self, df: pd.DataFrame, transformacao=None):
        faltando = df["caminho_jpeg"].isna().sum()
        if faltando:
            raise ValueError(f"{faltando} linhas sem caminho_jpeg; filtre antes")
        self.caminhos = df["caminho_jpeg"].tolist()
        self.rotulos = df["rotulo"].astype(int).tolist()
        self.pacientes = df["paciente"].tolist()
        self.transformacao = transformacao or transformacoes(False)

    def __len__(self) -> int:
        return len(self.caminhos)

    def __getitem__(self, i: int):
        # mamografia é tons de cinza; RGB repete o canal 3 vezes para a rede do ImageNet
        with Image.open(self.caminhos[i]) as im:
            imagem = im.convert("RGB")
        x = self.transformacao(imagem)
        y = torch.tensor(self.rotulos[i], dtype=torch.float32)
        return x, y, self.pacientes[i]


def transformacoes(treino: bool, tamanho: int = 224):
    """Redimensiona, vira tensor e normaliza. Aumento de dados só no treino."""
    passos = [T.Resize((tamanho, tamanho))]
    if treino:
        passos += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15)]
    passos += [T.ToTensor(), T.Normalize(MEDIA, DESVIO)]
    return T.Compose(passos)


# ---------------------------------------------------------------- rede

def criar_modelo(pre_treinado: bool = True) -> nn.Module:
    """ResNet18 (ImageNet se pre_treinado) com a última camada trocada por 1 saída (logit de maligno)."""
    pesos = models.ResNet18_Weights.DEFAULT if pre_treinado else None
    modelo = models.resnet18(weights=pesos)
    modelo.fc = nn.Linear(modelo.fc.in_features, 1)
    return modelo


# ---------------------------------------------------------------- treino

def treinar_uma_epoca(modelo, carregador, otimizador, perda, dispositivo) -> float:
    """Uma passada pelo treino. Devolve a perda média por imagem."""
    modelo.train()
    total, n = 0.0, 0
    for x, y, _ in carregador:
        x, y = x.to(dispositivo), y.to(dispositivo)
        otimizador.zero_grad()
        saida = modelo(x).squeeze(1)
        l = perda(saida, y)
        l.backward()
        otimizador.step()
        total += l.item() * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def avaliar(modelo, carregador, dispositivo):
    """Sem gradiente e em modo eval. Devolve (y, p, pacientes) em numpy, p = probabilidade de maligno."""
    modelo.eval()
    ys, ps, pacs = [], [], []
    for x, y, pac in carregador:
        logits = modelo(x.to(dispositivo)).squeeze(1)
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
        pacs.extend(pac)
    return np.concatenate(ys).astype(int), np.concatenate(ps), np.array(pacs)


def treinar(modelo, carregador_treino, carregador_val, epocas: int, dispositivo, caminho_melhor: str,
            paciencia: int = 5, lr: float = 1e-4, peso_decaimento: float = 1e-4, log=print) -> dict:
    """Treina com Adam, escolhe o melhor modelo pela AUC de validação e para após `paciencia` épocas sem melhora.

    No fim, o modelo em memória fica com os pesos da melhor época (também salvos em caminho_melhor).
    """
    modelo.to(dispositivo)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=peso_decaimento)
    perda = nn.BCEWithLogitsLoss()
    hist = {"perda_treino": [], "auc_val": [], "melhor_auc": float("-inf"), "melhor_epoca": 0}
    melhor_estado = copy.deepcopy(modelo.state_dict())
    sem_melhora = 0

    for epoca in range(1, epocas + 1):
        pt = treinar_uma_epoca(modelo, carregador_treino, otimizador, perda, dispositivo)
        y, p, _ = avaliar(modelo, carregador_val, dispositivo)
        try:
            a = auc(y, p)
        except ValueError:
            a = float("nan")
        hist["perda_treino"].append(pt)
        hist["auc_val"].append(a)
        log(f"época {epoca}: perda treino {pt:.4f} | AUC val {a:.4f}")

        if a > hist["melhor_auc"]:
            hist["melhor_auc"], hist["melhor_epoca"] = a, epoca
            melhor_estado = copy.deepcopy(modelo.state_dict())
            torch.save(melhor_estado, caminho_melhor)
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                log(f"parada antecipada na época {epoca}")
                break

    if not Path(caminho_melhor).exists():
        torch.save(melhor_estado, caminho_melhor)
    modelo.load_state_dict(melhor_estado)
    return hist
