"""Experimento: mesma receita de treino avaliada na divisão oficial e na divisão por paciente.

Condições
- A_oficial: treino oficial (menos 10% dos pacientes para validação), teste oficial inteiro.
- A_oficial_limpo: o MESMO modelo de A, avaliado no teste oficial sem os pacientes que também estão no treino.
- B_por_paciente: divisão 70/10/20 por paciente, estratificada (resultados/divisao_por_paciente.csv).

Escrito com apoio de IA (ver README). Escolhas explicadas em GUIA-DEFESA.md.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from mamografia.auditoria import auditar, carregar_descricoes, filtrar_teste_sem_vazamento
from mamografia.divisao import dividir_por_paciente
from mamografia.metricas import limiar_para_sensibilidade, resumo

CONDICOES = ["A_oficial", "A_oficial_limpo", "B_por_paciente"]


@dataclass
class Config:
    epocas: int = 15
    paciencia: int = 5
    sementes: list = field(default_factory=lambda: [0, 1, 2])
    tamanho: int = 224
    lote: int = 32
    lr: float = 1e-4
    pre_treinado: bool = True
    n_bootstrap: int = 2000
    sens_alvo: float = 0.9
    frac_val: float = 0.1
    semente_divisao: int = 42
    coluna: str = "cropped image file path"
    num_workers: int = 2
    dispositivo: str | None = None  # None = cuda se houver


def montar_condicoes(df: pd.DataFrame, semente: int = 42, divisao: pd.DataFrame | None = None,
                     frac_val: float = 0.1) -> dict:
    """{condição: (treino, val, teste)}. `divisao` (paciente, particao) fixa a condição B."""
    oficial = df[df["conjunto_oficial"] == "treino"]
    d = dividir_por_paciente(oficial, frac_teste=frac_val, frac_val=0.0, semente=semente)
    tr_a = d[d["particao"] == "treino"].drop(columns="particao")
    va_a = d[d["particao"] == "teste"].drop(columns="particao")
    te_a = df[df["conjunto_oficial"] == "teste"]

    if divisao is not None:
        mapa = dict(zip(divisao["paciente"], divisao["particao"]))
        b = df.assign(particao=df["paciente"].map(mapa))
        if b["particao"].isna().any():
            raise ValueError("divisão não cobre todos os pacientes")
    else:
        b = dividir_por_paciente(df, frac_teste=0.2, frac_val=frac_val, semente=semente)
    parte = {p: b[b["particao"] == p].drop(columns="particao") for p in ("treino", "val", "teste")}

    return {
        "A_oficial": (tr_a, va_a, te_a),
        "A_oficial_limpo": (tr_a, va_a, filtrar_teste_sem_vazamento(df)),
        "B_por_paciente": (parte["treino"], parte["val"], parte["teste"]),
    }


def _carregador(df, treino: bool, cfg: Config, semente: int):
    import torch

    from mamografia.nucleo import RecorteMamografia, transformacoes

    ds = RecorteMamografia(df, transformacoes(treino, cfg.tamanho))
    g = torch.Generator().manual_seed(semente)
    return torch.utils.data.DataLoader(
        ds, batch_size=cfg.lote, shuffle=treino, generator=g if treino else None,
        num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
    )


def _avaliar_teste(modelo, df_teste, limiar, cfg, dispositivo, semente):
    from mamografia.nucleo import avaliar

    y, p, pac = avaliar(modelo, _carregador(df_teste, False, cfg, semente), dispositivo)
    r = resumo(y, p, limiar, n=cfg.n_bootstrap, semente=semente, grupos=pac)
    return r, pd.DataFrame({"paciente": pac, "y": y, "p": p})


def _linha(cond, semente, r, hist, n_pac):
    linha = {"condicao": cond, "semente": semente, "n_lesoes": r["n"], "n_pacientes": n_pac,
             "limiar": r["limiar"], "melhor_epoca": hist["melhor_epoca"], "auc_val": hist["melhor_auc"]}
    for m in ("auc", "sensibilidade", "especificidade"):
        linha[m], linha[f"{m}_ic_inf"], linha[f"{m}_ic_sup"] = r[m]
    return linha


def grafico(tabela: pd.DataFrame, caminho: Path) -> None:
    """AUC no teste por condição: um ponto por semente (com IC 95% por paciente) e a média."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    azul, texto, cinza = "#257de0", "#1f1f1f", "#9c9c9c"
    rotulos = {"A_oficial": "A. Divisão oficial", "A_oficial_limpo": "A'. Oficial sem pacientes\nrepetidos no treino",
               "B_por_paciente": "B. Por paciente"}
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for i, cond in enumerate(CONDICOES):
        t = tabela[tabela["condicao"] == cond].sort_values("semente")
        if t.empty:
            continue
        desloc = np.linspace(-0.15, 0.15, len(t)) if len(t) > 1 else [0.0]
        for dx, (_, r) in zip(desloc, t.iterrows()):
            ax.errorbar(i + dx, r["auc"], yerr=[[r["auc"] - r["auc_ic_inf"]], [r["auc_ic_sup"] - r["auc"]]],
                        fmt="o", color=azul, ecolor=azul, elinewidth=2, capsize=0, markersize=6, zorder=3)
        media = t["auc"].mean()
        ax.hlines(media, i - 0.3, i + 0.3, color=texto, linewidth=2, zorder=2)
        ax.annotate(f"{media:.3f}", (i + 0.32, media), va="center", fontsize=9, color=texto)
    ax.set_xticks(range(len(CONDICOES)), [rotulos[c] for c in CONDICOES], color=texto, fontsize=9)
    ax.set_ylabel("AUC no teste", color=texto)
    ax.set_title("Benigno x maligno no CBIS-DDSM: mesma receita, três avaliações\n"
                 "pontos = sementes (IC 95%, bootstrap por paciente); traço = média", fontsize=10, color=texto)
    ax.grid(axis="y", color="#e5e5e5", linewidth=1)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(cinza)
    ax.tick_params(colors=cinza, labelcolor=texto)
    fig.text(0.01, 0.01, "Projeto de estudo. Não é para uso clínico.", fontsize=7, color=cinza)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(caminho)
    plt.close(fig)


def rodar_experimento(pasta_kaggle, saida, cfg: Config | None = None, divisao_csv=None, log=print) -> pd.DataFrame:
    """Roda A, A' e B para cada semente e grava resultados.csv, predicoes.csv, resumo.json e grafico_auc.png."""
    import torch

    from mamografia.nucleo import avaliar, criar_modelo, mapear_jpeg, semear, treinar

    cfg = cfg or Config()
    pasta_kaggle, saida = Path(pasta_kaggle), Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    dispositivo = cfg.dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
    inicio = time.time()

    df = carregar_descricoes(pasta_kaggle / "csv")
    aud = {t or "total": auditar(df, tipo=t) for t in (None, "mass", "calc")}
    df = mapear_jpeg(df, pasta_kaggle, cfg.coluna)
    sem_imagem = int(df["caminho_jpeg"].isna().sum())
    log(f"{len(df)} lesões, {sem_imagem} sem imagem (descartadas), dispositivo {dispositivo}")
    df = df.dropna(subset=["caminho_jpeg"]).reset_index(drop=True)

    divisao = pd.read_csv(divisao_csv) if divisao_csv else None
    conds = montar_condicoes(df, cfg.semente_divisao, divisao, cfg.frac_val)

    linhas, predicoes = [], []
    for semente in cfg.sementes:
        for cond_treino, avaliadas in [("A_oficial", ["A_oficial", "A_oficial_limpo"]),
                                       ("B_por_paciente", ["B_por_paciente"])]:
            tr, va, _ = conds[cond_treino]
            log(f"== {cond_treino} | semente {semente} | treino {len(tr)} val {len(va)}")
            semear(semente)
            modelo = criar_modelo(cfg.pre_treinado)
            hist = treinar(modelo, _carregador(tr, True, cfg, semente), _carregador(va, False, cfg, semente),
                           cfg.epocas, dispositivo, str(saida / f"modelo_{cond_treino}_s{semente}.pt"),
                           paciencia=cfg.paciencia, lr=cfg.lr, log=log)
            yv, pv, _ = avaliar(modelo, _carregador(va, False, cfg, semente), dispositivo)
            limiar = limiar_para_sensibilidade(yv, pv, cfg.sens_alvo)  # escolhido na validação
            for cond in avaliadas:
                te = conds[cond][2]
                r, pred = _avaliar_teste(modelo, te, limiar, cfg, dispositivo, semente)
                linhas.append(_linha(cond, semente, r, hist, te["paciente"].nunique()))
                predicoes.append(pred.assign(condicao=cond, semente=semente))
                log(f"   {cond}: AUC {r['auc'][0]:.3f} [{r['auc'][1]:.3f}, {r['auc'][2]:.3f}] "
                    f"sens {r['sensibilidade'][0]:.3f} esp {r['especificidade'][0]:.3f}")

    tabela = pd.DataFrame(linhas)
    tabela.to_csv(saida / "resultados.csv", index=False)
    pd.concat(predicoes).to_csv(saida / "predicoes.csv", index=False)
    medias = tabela.groupby("condicao")[["auc", "sensibilidade", "especificidade"]].agg(["mean", "std"])
    media_auc = tabela.groupby("condicao")["auc"].mean()
    resumo_json = {
        "pergunta": "Quanto o desempenho cai quando a avaliação separa por paciente?",
        "auditoria": aud,
        "lesoes_sem_imagem": sem_imagem,
        "config": asdict(cfg),
        "dispositivo": dispositivo,
        "minutos": round((time.time() - inicio) / 60, 1),
        "condicoes": {c: {f"{m}_{s}": float(v) for (m, s), v in medias.loc[c].items()} for c in medias.index},
        "diferencas_auc_media": {
            "A_menos_B": float(media_auc.get("A_oficial", np.nan) - media_auc.get("B_por_paciente", np.nan)),
            "A_menos_A_limpo": float(media_auc.get("A_oficial", np.nan) - media_auc.get("A_oficial_limpo", np.nan)),
        },
        "aviso": "Projeto de estudo. Não é para uso clínico.",
    }
    (saida / "resumo.json").write_text(json.dumps(resumo_json, indent=2, ensure_ascii=False), encoding="utf-8")
    grafico(tabela, saida / "grafico_auc.png")
    log(f"pronto em {resumo_json['minutos']} min: {saida}")
    return tabela
