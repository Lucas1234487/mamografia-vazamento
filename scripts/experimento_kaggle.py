"""Roda o experimento completo (A, A' e B) a partir da pasta do dataset do Kaggle.

Uso no Kaggle:
  python scripts/experimento_kaggle.py --kaggle /kaggle/input/cbis-ddsm-breast-cancer-image-dataset \
      --saida /kaggle/working/resultados_kaggle
Teste rápido: --epocas 1 --sementes 0 --tamanho 64
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mamografia.experimento import Config, rodar_experimento  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", required=True, help="pasta com csv/ e jpeg/")
    ap.add_argument("--saida", default="resultados_kaggle")
    ap.add_argument("--epocas", type=int, default=15)
    ap.add_argument("--paciencia", type=int, default=5)
    ap.add_argument("--sementes", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tamanho", type=int, default=224)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sem-pre-treino", action="store_true")
    ap.add_argument("--divisao", default=str(RAIZ / "resultados" / "divisao_por_paciente.csv"),
                    help="CSV paciente,particao da condição B ('' para gerar de novo)")
    a = ap.parse_args()

    cfg = Config(epocas=a.epocas, paciencia=a.paciencia, sementes=a.sementes, tamanho=a.tamanho, lote=a.lote,
                 lr=a.lr, num_workers=a.workers, pre_treinado=not a.sem_pre_treino)
    tabela = rodar_experimento(a.kaggle, a.saida, cfg, divisao_csv=a.divisao or None)
    cols = ["condicao", "semente", "auc", "auc_ic_inf", "auc_ic_sup", "sensibilidade", "especificidade"]
    print(tabela[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
