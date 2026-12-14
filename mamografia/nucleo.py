"""Núcleo do modelo: ESTE ARQUIVO É DO LUCAS.

Só tem assinaturas vazias. As tarefas, dicas e critérios de pronto estão em EXERCICIOS.md.
Os testes em tests/test_nucleo.py ficam "pulados" até cada função ser implementada.
"""
from __future__ import annotations

import pandas as pd


def mapear_jpeg(df: pd.DataFrame, pasta_kaggle: str, coluna: str = "cropped image file path") -> pd.DataFrame:
    """Exercício 2. Devolve uma cópia de df com a coluna 'caminho_jpeg' apontando para um arquivo que existe."""
    raise NotImplementedError("Exercício 2 (EXERCICIOS.md)")


class RecorteMamografia:  # Exercício 3: herdar de torch.utils.data.Dataset
    """Uma amostra = (imagem como tensor, rotulo 0/1, id do paciente)."""

    def __init__(self, df: pd.DataFrame, transformacao=None):
        raise NotImplementedError("Exercício 3 (EXERCICIOS.md)")

    def __len__(self) -> int:
        raise NotImplementedError("Exercício 3 (EXERCICIOS.md)")

    def __getitem__(self, i: int):
        raise NotImplementedError("Exercício 3 (EXERCICIOS.md)")


def transformacoes(treino: bool, tamanho: int = 224):
    """Exercício 4. Devolve a transformação de imagem (com aumento de dados só se treino=True)."""
    raise NotImplementedError("Exercício 4 (EXERCICIOS.md)")


def criar_modelo(pre_treinado: bool = True):
    """Exercício 5. Rede que recebe (N, 3, H, W) e devolve (N, 1) logits."""
    raise NotImplementedError("Exercício 5 (EXERCICIOS.md)")


def treinar_uma_epoca(modelo, carregador, otimizador, perda, dispositivo) -> float:
    """Exercício 6. Uma passada no treino. Devolve a perda média."""
    raise NotImplementedError("Exercício 6 (EXERCICIOS.md)")


def avaliar(modelo, carregador, dispositivo):
    """Exercício 6. Sem gradiente. Devolve (y, p, pacientes) como arrays numpy, p entre 0 e 1."""
    raise NotImplementedError("Exercício 6 (EXERCICIOS.md)")


def treinar(modelo, carregador_treino, carregador_val, epocas: int, dispositivo, caminho_melhor: str) -> dict:
    """Exercício 7. Laço completo com parada antecipada pela AUC de validação. Devolve o histórico."""
    raise NotImplementedError("Exercício 7 (EXERCICIOS.md)")
