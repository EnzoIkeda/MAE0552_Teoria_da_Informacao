"""Gera a versão reduzida dos CSVs do Oracle's Elixir (só as colunas de data.USECOLS).

Os CSVs originais têm 165 colunas e o projeto usa 54. A cópia é feita como texto, sem converter
nenhum valor, então data.load_raw devolve a mesma tabela com os arquivos originais ou reduzidos.

Uso:
    python reduzir_dados.py PASTA_ORIGINAL Dataset_projeto_final
"""
import csv
import os
import sys

from data import USECOLS


def reduzir(origem, destino):
    cols = set(USECOLS)
    os.makedirs(destino, exist_ok=True)
    for nome in sorted(f for f in os.listdir(origem) if f.lower().endswith(".csv")):
        with open(os.path.join(origem, nome), newline="", encoding="utf-8") as fi, \
                open(os.path.join(destino, nome), "w", newline="", encoding="utf-8") as fo:
            leitor = csv.reader(fi)
            escritor = csv.writer(fo, lineterminator="\n")
            cabecalho = next(leitor)
            idx = [i for i, c in enumerate(cabecalho) if c in cols]
            escritor.writerow([cabecalho[i] for i in idx])
            for linha in leitor:
                escritor.writerow([linha[i] for i in idx])
        print(f"  {nome}: {len(idx)} colunas")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    reduzir(sys.argv[1], sys.argv[2])
