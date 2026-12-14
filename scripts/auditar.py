"""Auditoria de vazamento da divisão oficial do CBIS-DDSM.

Uso: python scripts/auditar.py --pasta dados/csv [--saida resultados/auditoria.json]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mamografia.auditoria import auditar, carregar_descricoes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", required=True, help="pasta com os 4 CSVs de descrição")
    ap.add_argument("--saida", default="resultados/auditoria.json")
    a = ap.parse_args()

    df = carregar_descricoes(a.pasta)
    resultado = {t or "total": auditar(df, tipo=t) for t in (None, "mass", "calc")}
    for nome, r in resultado.items():
        print(f"[{nome}] pacientes treino={r['pacientes_treino']} teste={r['pacientes_teste']} "
              f"em comum={r['pacientes_em_comum']} | imagens em comum={r['imagens_em_comum']} | "
              f"lesões do teste de pacientes em comum={r['lesoes_teste_de_pacientes_em_comum']}"
              f"/{r['lesoes_teste']}")
    Path(a.saida).parent.mkdir(parents=True, exist_ok=True)
    Path(a.saida).write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"salvo em {a.saida}")


if __name__ == "__main__":
    main()
