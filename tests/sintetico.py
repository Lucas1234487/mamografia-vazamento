"""Gera uma cópia em miniatura do dataset do Kaggle (csv/ + jpeg/<SeriesUID>/) para os testes.

Malignos ganham um quadrado claro no centro, então até uma rede pequena consegue aprender algo.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from tests.conftest import CAB_CALC, CAB_MASS

ESTUDO = "1.2.840.0"


def _imagem(rng, maligno: bool, tam: int = 48) -> np.ndarray:
    img = rng.integers(0, 120, (tam + rng.integers(0, 20), tam)).astype("uint8")
    if maligno:
        h, w = img.shape
        img[h // 3: 2 * h // 3, w // 3: 2 * w // 3] = 240
    return img


def _mascara(tam: int = 48) -> np.ndarray:
    m = np.zeros((tam, tam), dtype="uint8")
    m[10:30, 10:30] = 255
    return m


def criar_kaggle_falso(raiz: Path, n_pacientes: int = 40, semente: int = 0,
                       mascara_junto: bool = True, com_dicom_info: bool = False) -> Path:
    """Cria raiz/csv/*.csv e raiz/jpeg/... Devolve raiz.

    mascara_junto=True põe a máscara (binária) na mesma pasta do recorte, como acontece no Kaggle.
    Os pacientes 0 e 1 aparecem com massa no treino e calcificação no teste (vazamento proposital).
    """
    rng = np.random.default_rng(semente)
    (raiz / "csv").mkdir(parents=True, exist_ok=True)
    linhas = {k: [] for k in ["mass_train", "mass_test", "calc_train", "calc_test"]}
    info = []
    contador = 0

    def nova_serie():
        nonlocal contador
        contador += 1
        return f"1.3.6.{semente}.{contador}"

    for i in range(n_pacientes):
        pac = f"P_{i:05d}"
        maligno = bool(i % 2)
        tipo = "mass" if i % 3 else "calc"
        conjunto = "test" if i % 5 == 0 else "train"
        destinos = [(tipo, conjunto, maligno, "LEFT")]
        if i in (0, 1):  # vazamento: mesmo paciente nos dois lados
            destinos = [("mass", "train", maligno, "LEFT"), ("calc", "test", not maligno, "RIGHT")]
        for tp, cj, mal, lado in destinos:
            prefixo = {"mass": "Mass", "calc": "Calc"}[tp] + ("-Training" if cj == "train" else "-Test")
            pasta = f"{prefixo}_{pac}_{lado}_CC"
            s_full, s_crop = nova_serie(), nova_serie()
            s_mask = s_crop if mascara_junto else nova_serie()
            for serie in {s_full, s_crop, s_mask}:
                (raiz / "jpeg" / serie).mkdir(parents=True, exist_ok=True)
            Image.fromarray(_imagem(rng, mal, 96)).save(raiz / "jpeg" / s_full / "1-1.jpg")
            nome_crop, nome_mask = ("2-1.jpg", "1-2.jpg") if mascara_junto else ("1-1.jpg", "1-1.jpg")
            Image.fromarray(_imagem(rng, mal)).save(raiz / "jpeg" / s_crop / nome_crop)
            Image.fromarray(_mascara()).save(raiz / "jpeg" / s_mask / nome_mask)
            info += [
                (f"CBIS-DDSM/jpeg/{s_full}/1-1.jpg", s_full, "full mammogram images"),
                (f"CBIS-DDSM/jpeg/{s_crop}/{nome_crop}", s_crop, "cropped images"),
                (f"CBIS-DDSM/jpeg/{s_mask}/{nome_mask}", s_mask, "ROI mask images"),
            ]
            pat = "MALIGNANT" if mal else rng.choice(["BENIGN", "BENIGN_WITHOUT_CALLBACK"])
            extra = ["X", "Y"]
            linhas[f"{tp}_{cj}"].append([
                pac, "3", lado, "CC", "1", "mass" if tp == "mass" else "calcification", *extra, "4", pat, "3",
                f"{pasta}/{ESTUDO}/{s_full}/000000.dcm",
                f"{pasta}_1/{ESTUDO}/{s_crop}/000000.dcm\n",
                f"{pasta}_1/{ESTUDO}/{s_mask}/000001.dcm",
            ])

    nomes = {
        "mass_train": ("mass_case_description_train_set.csv", CAB_MASS),
        "mass_test": ("mass_case_description_test_set.csv", CAB_MASS),
        "calc_train": ("calc_case_description_train_set.csv", CAB_CALC),
        "calc_test": ("calc_case_description_test_set.csv", CAB_CALC),
    }
    for k, (nome, cab) in nomes.items():
        with open(raiz / "csv" / nome, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cab)
            w.writerows(linhas[k])
    if com_dicom_info:
        with open(raiz / "csv" / "dicom_info.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_path", "SeriesInstanceUID", "SeriesDescription"])
            w.writerows(info)
    return raiz
