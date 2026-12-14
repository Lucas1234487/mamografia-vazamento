"""Fixture sintética pequena no formato dos CSVs de descrição do CBIS-DDSM.

Cenário montado à mão para os números esperados serem conhecidos:
- treino oficial: P_00001, P_00002, P_00003, P_00005, P_00006 (5 pacientes)
- teste oficial:  P_00003, P_00004, P_00006, P_00007 (4 pacientes)
- pacientes em comum: P_00003 e P_00006 (2)
- imagem em comum: só P_00003 LEFT MLO (aparece em mass treino e mass teste)
  P_00006 está nos dois, mas com mamas diferentes (RIGHT CC no treino, LEFT CC no teste)
"""
import csv

import pytest

CAB_MASS = [
    "patient_id", "breast_density", "left or right breast", "image view", "abnormality id",
    "abnormality type", "mass shape", "mass margins", "assessment", "pathology", "subtlety",
    "image file path", "cropped image file path", "ROI mask file path",
]
CAB_CALC = [
    "patient_id", "breast density", "left or right breast", "image view", "abnormality id",
    "abnormality type", "calc type", "calc distribution", "assessment", "pathology", "subtlety",
    "image file path", "cropped image file path", "ROI mask file path",
]


def _linha(prefixo, paciente, lado, vista, abn, tipo, patologia):
    pasta = f"{prefixo}_{paciente}_{lado}_{vista}"
    return [
        paciente, "3", lado, vista, str(abn), tipo, "X", "Y", "4", patologia, "3",
        f"{pasta}/1.2.3/4.5.6/000000.dcm",
        f"{pasta}_{abn}/1.2.3/4.5.6/000000.dcm",
        f"{pasta}_{abn}/1.2.3/4.5.6/000001.dcm",
    ]


ARQUIVOS = {
    "mass_case_description_train_set.csv": (CAB_MASS, [
        _linha("Mass-Training", "P_00001", "LEFT", "CC", 1, "mass", "MALIGNANT"),
        _linha("Mass-Training", "P_00002", "RIGHT", "MLO", 1, "mass", "BENIGN"),
        _linha("Mass-Training", "P_00003", "LEFT", "MLO", 1, "mass", "BENIGN_WITHOUT_CALLBACK"),
    ]),
    "mass_case_description_test_set.csv": (CAB_MASS, [
        _linha("Mass-Test", "P_00003", "LEFT", "MLO", 2, "mass", "MALIGNANT"),
        _linha("Mass-Test", "P_00004", "RIGHT", "CC", 1, "mass", "BENIGN"),
    ]),
    "calc_case_description_train_set.csv": (CAB_CALC, [
        _linha("Calc-Training", "P_00005", "LEFT", "CC", 1, "calcification", "BENIGN"),
        _linha("Calc-Training", "P_00006", "RIGHT", "CC", 1, "calcification", "MALIGNANT"),
    ]),
    "calc_case_description_test_set.csv": (CAB_CALC, [
        _linha("Calc-Test", "P_00006", "LEFT", "CC", 1, "calcification", "BENIGN"),
        _linha("Calc-Test", "P_00007", "RIGHT", "MLO", 1, "calcification", "MALIGNANT"),
    ]),
}


@pytest.fixture
def pasta_csv(tmp_path):
    for nome, (cab, linhas) in ARQUIVOS.items():
        with open(tmp_path / nome, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cab)
            w.writerows(linhas)
    return tmp_path
