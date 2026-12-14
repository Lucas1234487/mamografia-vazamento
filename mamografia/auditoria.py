"""Auditoria de vazamento entre o treino e o teste oficiais do CBIS-DDSM.

A divisão oficial separa por lesão, não por paciente. Aqui a gente lê os quatro CSVs
de descrição, descobre o paciente de cada linha e conta quem aparece dos dois lados.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

PADRAO_PACIENTE = re.compile(r"P_\d{5}")

ARQUIVOS = {
    ("mass", "treino"): "mass_case_description_train_set.csv",
    ("mass", "teste"): "mass_case_description_test_set.csv",
    ("calc", "treino"): "calc_case_description_train_set.csv",
    ("calc", "teste"): "calc_case_description_test_set.csv",
}


def extrair_paciente(texto: str) -> str:
    """Devolve o id do paciente (ex.: P_00016) achado em um id ou caminho de arquivo."""
    achado = PADRAO_PACIENTE.search(str(texto))
    if not achado:
        raise ValueError(f"sem id de paciente em: {texto!r}")
    return achado.group(0)


def carregar_descricoes(pasta: str | Path) -> pd.DataFrame:
    """Lê os 4 CSVs e junta numa tabela só, uma linha por lesão (achado).

    Colunas novas: paciente, lado, vista, imagem (paciente_lado_vista), tipo (mass/calc),
    conjunto_oficial (treino/teste), patologia e rotulo (1 = maligno, 0 = benigno).
    """
    pasta = Path(pasta)
    partes = []
    for (tipo, conjunto), nome in ARQUIVOS.items():
        caminho = pasta / nome
        if not caminho.exists():
            raise FileNotFoundError(f"faltou {caminho}")
        df = pd.read_csv(caminho, dtype=str)
        df.columns = [c.strip() for c in df.columns]
        # o id do paciente vem da coluna patient_id; se faltar, sai do caminho da imagem
        origem = df["patient_id"] if "patient_id" in df.columns else df["image file path"]
        df["paciente"] = origem.map(extrair_paciente)
        df["lado"] = df["left or right breast"].str.strip().str.upper()
        df["vista"] = df["image view"].str.strip().str.upper()
        df["imagem"] = df["paciente"] + "_" + df["lado"] + "_" + df["vista"]
        df["tipo"] = tipo
        df["conjunto_oficial"] = conjunto
        df["patologia"] = df["pathology"].str.strip().str.upper()
        df["rotulo"] = (df["patologia"] == "MALIGNANT").astype(int)
        partes.append(df)
    return pd.concat(partes, ignore_index=True)


def auditar(df: pd.DataFrame, tipo: str | None = None) -> dict:
    """Conta pacientes, imagens e lesões em comum entre treino e teste oficiais."""
    if tipo is not None:
        df = df[df["tipo"] == tipo]
    treino = df[df["conjunto_oficial"] == "treino"]
    teste = df[df["conjunto_oficial"] == "teste"]
    pac_comum = sorted(set(treino["paciente"]) & set(teste["paciente"]))
    img_comum = set(treino["imagem"]) & set(teste["imagem"])
    return {
        "tipo": tipo or "mass+calc",
        "pacientes_treino": treino["paciente"].nunique(),
        "pacientes_teste": teste["paciente"].nunique(),
        "pacientes_em_comum": len(pac_comum),
        "lista_pacientes_em_comum": pac_comum,
        "imagens_treino": treino["imagem"].nunique(),
        "imagens_teste": teste["imagem"].nunique(),
        "imagens_em_comum": len(img_comum),
        "lesoes_treino": len(treino),
        "lesoes_teste": len(teste),
        "lesoes_teste_de_pacientes_em_comum": int(teste["paciente"].isin(pac_comum).sum()),
    }


def filtrar_teste_sem_vazamento(df: pd.DataFrame) -> pd.DataFrame:
    """Teste oficial sem os pacientes que também aparecem no treino oficial."""
    no_treino = set(df.loc[df["conjunto_oficial"] == "treino", "paciente"])
    teste = df[df["conjunto_oficial"] == "teste"]
    return teste[~teste["paciente"].isin(no_treino)].copy()
