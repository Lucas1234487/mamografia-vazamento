"""Divisão treino/validação/teste por paciente, estratificada e com semente fixa.

Regra: todas as lesões de um paciente vão para a mesma partição. A estratificação é pelo
paciente ter ou não alguma lesão maligna, para cada partição ter uma taxa parecida.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def dividir_por_paciente(
    df: pd.DataFrame,
    frac_teste: float = 0.2,
    frac_val: float = 0.1,
    semente: int = 42,
) -> pd.DataFrame:
    """Devolve uma cópia de df com a coluna 'particao' (treino, val, teste).

    df precisa das colunas 'paciente' e 'rotulo'. As frações são de pacientes, não de lesões.
    """
    if not (0 < frac_teste < 1) or not (0 <= frac_val < 1) or frac_teste + frac_val >= 1:
        raise ValueError("frações inválidas: precisa 0 < teste, 0 <= val e teste + val < 1")

    pacientes = df.groupby("paciente")["rotulo"].max().sort_index()
    ids, estrato = pacientes.index.to_numpy(), pacientes.to_numpy()

    resto, teste = train_test_split(
        ids, test_size=frac_teste, stratify=estrato, random_state=semente
    )
    particao = {p: "teste" for p in teste}
    if frac_val > 0:
        estrato_resto = pacientes.loc[resto].to_numpy()
        treino, val = train_test_split(
            resto, test_size=frac_val / (1 - frac_teste), stratify=estrato_resto,
            random_state=semente,
        )
        particao.update({p: "val" for p in val})
    else:
        treino = resto
    particao.update({p: "treino" for p in treino})

    saida = df.copy()
    saida["particao"] = saida["paciente"].map(particao)
    return saida


def salvar_divisao(df: pd.DataFrame, caminho: str | Path) -> Path:
    """Salva um CSV com uma linha por paciente: paciente, particao, tem_maligno."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tabela = (
        df.groupby("paciente")
        .agg(particao=("particao", "first"), tem_maligno=("rotulo", "max"))
        .reset_index()
        .sort_values("paciente")
    )
    tabela.to_csv(caminho, index=False)
    return caminho
