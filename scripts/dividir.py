"""Gera a divisão por paciente (estratificada, semente fixa) a partir dos 4 CSVs.

Uso: python scripts/dividir.py --pasta dados/csv [--teste 0.2 --val 0.1 --semente 42]
Saída: resultados/divisao_por_paciente.csv (uma linha por paciente)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mamografia.auditoria import carregar_descricoes  # noqa: E402
from mamografia.divisao import dividir_por_paciente, salvar_divisao  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", required=True)
    ap.add_argument("--teste", type=float, default=0.2)
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--saida", default="resultados/divisao_por_paciente.csv")
    a = ap.parse_args()

    df = dividir_por_paciente(carregar_descricoes(a.pasta), a.teste, a.val, a.semente)
    salvar_divisao(df, a.saida)
    resumo = df.groupby("particao").agg(
        pacientes=("paciente", "nunique"), lesoes=("rotulo", "size"), malignas=("rotulo", "mean"))
    print(resumo.round(3).to_string())
    print(f"salvo em {a.saida}")


if __name__ == "__main__":
    main()
