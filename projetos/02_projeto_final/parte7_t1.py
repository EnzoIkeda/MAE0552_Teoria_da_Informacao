"""Parte 7 - A T1 em bits: favorito, azarão e a surpresa das séries do Mundial (2022-2025).

Pergunta: as campanhas da T1 no Mundial foram surpreendentes? Quanto, em bits?

1. Força ANTES do jogo: Elo contínuo desde 2014, com todas as ligas cujos times disputaram torneios internacionais.
   Só entram jogos anteriores ao corte, então a força não usa o resultado que se quer prever (diferente do
   "time-ano" das Partes 2 e 4, que usa o ano inteiro).
2. Validação: o Elo registra a chance prevista de cada jogo ANTES de atualizar a nota (previsão sequencial). K e a
   regressão anual são escolhidos pela menor log-loss em 2016-2021 e avaliados em 2022-2025, os anos da T1. A
   log-loss em bits é a surpresa média das previsões; H(V) - log-loss é um limite inferior para I(Elo; V).
   A calibração da chance da série é conferida em todas as melhores de cinco da base.
3. Chance da série: com p = P(vencer um jogo) pelo Elo e jogos independentes, P(vencer uma md5) =
   sum_k C(2+k, k) p^3 (1-p)^k, k = 0..2.
4. Surpresa (autoinformação) do resultado observado: -log2 P(resultado), em bits. A entropia H(P) da série é a
   surpresa MÉDIA que se esperava antes dela. Com a chance calculada antes de cada série, a surpresa da campanha é
   a soma das surpresas das séries (regra da cadeia: P(campanha) = produto das P(série | o que veio antes)).
5. Volcano plot (descritivo): KDA de cada jogador na temporada regular da LCK contra os demais da mesma posição.
   O KDA final é em boa parte consequência das vitórias (Parte 6), então o painel descreve a temporada, não prevê.

Atenção: no Oracle's Elixir a liga "WLDs" inclui as SELETIVAS regionais (ex.: LCK, setembro de 2024). O início do
Mundial propriamente dito é o primeiro jogo da "WLDs" entre times de ligas diferentes.
"""
import itertools
import os
from math import comb, log2

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

# torneios entre ligas; os da segunda linha também definem quais ligas entram no Elo
INTERNACIONAIS = {"Riot", "DCGI", "AC", "LTA",
                  "WLDs", "MSI", "FST", "MSC", "EWC", "IEM", "ASI"}
DEFINEM_LIGAS = {"WLDs", "MSI", "FST", "MSC", "EWC", "IEM", "ASI"}
# mesma organização com nome novo (o Oracle's Elixir trata como times diferentes)
RENOMEADOS = {"SK Telecom T1": "T1", "Samsung Galaxy": "Gen.G", "KSV eSports": "Gen.G"}
GRADE_K = (10, 15, 20, 25, 32, 40)
GRADE_RET = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0)
ANOS_AJUSTE = range(2016, 2022)      # escolha de K e da regressão
ANOS_TESTE = range(2022, 2026)       # avaliação (os anos da T1)
# configurações "compatíveis com os dados": verossimilhança das md5 de 2016-2021 de pelo menos 1/8 da melhor,
# isto é, no máximo 3 bits a mais de log-loss somada (limiar de Royall)
TOLERANCIA_BITS = 3.0
ANOS = (2022, 2023, 2024, 2025)
TIME = "T1"
# rival em destaque no volcano plot de cada ano (o rival da narrativa)
DESTAQUE = {2022: ["Kiwoom DRX"], 2023: ["Gen.G"], 2024: ["Gen.G"], 2025: ["Gen.G", "KT Rolster"]}
FASE = {(2022, "Royal Never Give Up"): "quartas", (2022, "JD Gaming"): "semi", (2022, "Kiwoom DRX"): "final",
        (2023, "LNG Esports"): "quartas", (2023, "JD Gaming"): "semi", (2023, "Weibo Gaming"): "final",
        (2024, "Dplus Kia"): "seletiva LCK", (2024, "KT Rolster"): "seletiva LCK", (2024, "Top Esports"): "quartas",
        (2024, "Gen.G"): "semi", (2024, "Bilibili Gaming"): "final",
        (2025, "Invictus Gaming"): "play-in", (2025, "Anyone's Legend"): "quartas", (2025, "Top Esports"): "semi",
        (2025, "KT Rolster"): "final"}


# --------------------------------------------------------------------------- #
# Dados
# --------------------------------------------------------------------------- #
def _times(raw):
    t = raw[(raw.position == "team") & raw.result.notna() & raw.date.notna() & raw.teamname.notna()][
        ["gameid", "date", "year", "league", "teamname", "side", "result"]].copy()
    t["date"] = pd.to_datetime(t.date)
    t["teamname"] = t.teamname.replace(RENOMEADOS)
    return t


def _casas(T):
    """Liga de origem de cada (ano, time): a liga não internacional em que o time mais jogou no ano."""
    t = T[~T.league.isin(INTERNACIONAIS)]
    return t.groupby(["year", "teamname"]).league.agg(lambda s: s.value_counts().idxmax()).to_dict()


def ligas_elo(T, casa):
    """Torneios internacionais + ligas de origem de todo time que disputou um deles (em qualquer ano)."""
    x = T[T.league.isin(DEFINEM_LIGAS)][["year", "teamname"]].drop_duplicates()
    casas = {casa.get((y, k)) for y, k in zip(x.year, x.teamname)} - {None}
    return sorted(casas | INTERNACIONAIS)


def _jogos(T, ligas, anos=None):
    """Uma linha por jogo (azul x vermelho), em ordem cronológica."""
    t = T[T.league.isin(ligas)]
    if anos is not None:
        t = t[t.year.isin(anos)]
    b = t[t.side == "Blue"].set_index("gameid")
    r = t[t.side == "Red"].set_index("gameid")
    g = b.join(r, lsuffix="_b", rsuffix="_r", how="inner").reset_index()
    g = g[g.result_b != g.result_r]                     # descarta as poucas partidas com dois derrotados
    g["date"], g["year"], g["league"] = g.date_b, g.year_b, g.league_b
    return g.sort_values("date", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Elo
# --------------------------------------------------------------------------- #
def p_jogo(ea, eb):
    return 1 / (1 + 10 ** ((np.asarray(eb) - np.asarray(ea)) / 400))


def p_serie(p, n):
    """P(vencer uma melhor-de-n), jogos independentes com P(vencer um jogo) = p."""
    v = n // 2 + 1
    return sum(comb(v - 1 + k, k) * p ** v * (1 - p) ** k for k in range(v))


def h2(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def elo_anual(g, ate, K=20):
    """Comparação: Elo que recomeça em 1500 todo ano, com os jogos de g anteriores a 'ate'."""
    E = {}
    for a, b, rb, d in zip(g.teamname_b, g.teamname_r, g.result_b, g.date):
        if d >= ate:
            break
        ea, eb = E.get(a, 1500.0), E.get(b, 1500.0)
        pa = 1 / (1 + 10 ** ((eb - ea) / 400))
        E[a] = ea + K * (rb - pa)
        E[b] = eb - K * (rb - pa)
    return E


def elo_continuo(g, casa, K=20, retencao=0.75, cortes=()):
    """Elo contínuo desde 2014 sobre os jogos g (cronológicos), numa única passada.

    Na virada do ano cada time regride em direção à MÉDIA DA SUA LIGA (mantém 'retencao' da distância); times que
    ficaram um ano sem jogar também regridem. Um time novo entra com a média atual da sua liga. Assim a força das
    ligas, aprendida nos torneios internacionais, se acumula entre os anos.

    Devolve (fotos, ea, eb): fotos[c] = Elo de cada time com os jogos anteriores ao corte c; ea e eb = Elo do azul
    e do vermelho imediatamente ANTES de cada jogo (a previsão sequencial, sem olhar o próprio resultado).
    """
    membros = {}
    for (y, k), lg in casa.items():
        membros.setdefault((y, lg), []).append(k)
    cortes = sorted(cortes)
    fotos, ci = {}, 0
    E, ultima, ativos, ano = {}, {}, set(), None
    n = len(g)
    ea_out, eb_out = np.empty(n), np.empty(n)

    def media(ks):
        v = [E[k] for k in ks if k in E]
        return float(np.mean(v)) if v else 1500.0

    for i, (a, b, rb, d, y) in enumerate(zip(g.teamname_b.to_numpy(), g.teamname_r.to_numpy(),
                                             g.result_b.to_numpy(), g.date.to_numpy(), g.year.to_numpy())):
        while ci < len(cortes) and d >= cortes[ci]:
            fotos[cortes[ci]] = dict(E)
            ci += 1
        if y != ano:
            if ano is not None:                      # virada do ano: regride para a média da liga
                por_liga = {}
                for k in sorted(ativos):          # ordem fixa: a soma em ponto flutuante não depende do hash
                    if k in ultima:
                        por_liga.setdefault(ultima[k], []).append(E[k])
                medias = {lg: float(np.mean(v)) for lg, v in por_liga.items()}
                for k in E:
                    lg = ultima.get(k)
                    if lg in medias:
                        E[k] = medias[lg] + retencao * (E[k] - medias[lg])
            ano, ativos = y, set()
        for k in (a, b):
            lg = casa.get((y, k))
            if lg is not None:
                ultima[k] = lg
            if k not in E:
                E[k] = media(membros.get((y, lg), ())) if lg is not None else 1500.0
            ativos.add(k)
        ea, eb = E[a], E[b]
        ea_out[i], eb_out[i] = ea, eb
        delta = K * (rb - 1 / (1 + 10 ** ((eb - ea) / 400)))
        E[a] = ea + delta
        E[b] = eb - delta
    for c in cortes[ci:]:
        fotos[c] = dict(E)
    return fotos, ea_out, eb_out


def log_loss_bits(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log2(p) + (1 - y) * np.log2(1 - p)))


def series(g, ea, eb, gap_h=8):
    """Agrupa jogos seguidos entre o mesmo par (intervalo < gap_h horas) em séries.

    t1 e t2 em ordem alfabética; e1 e e2 = Elo antes do primeiro jogo da série.
    """
    azul_e_t1 = (g.teamname_b <= g.teamname_r).to_numpy()
    d = pd.DataFrame({"t1": np.where(azul_e_t1, g.teamname_b, g.teamname_r),
                      "t2": np.where(azul_e_t1, g.teamname_r, g.teamname_b),
                      "v1": np.where(azul_e_t1, g.result_b, 1 - g.result_b),
                      "e1": np.where(azul_e_t1, ea, eb), "e2": np.where(azul_e_t1, eb, ea),
                      "date": g.date, "ano": g.year, "liga": g.league})
    d = d.sort_values(["t1", "t2", "date"], kind="stable")
    novo = (d.t1 != d.t1.shift()) | (d.t2 != d.t2.shift()) | (d.date.diff() > pd.Timedelta(hours=gap_h))
    d["sid"] = novo.cumsum().to_numpy()
    s = d.groupby("sid").agg(t1=("t1", "first"), t2=("t2", "first"), inicio=("date", "min"), ano=("ano", "first"),
                             liga=("liga", "first"), jogos=("v1", "size"), v1=("v1", "sum"),
                             e1=("e1", "first"), e2=("e2", "first")).reset_index(drop=True)
    s["v1"] = s.v1.astype(int)
    s["v2"] = s.jogos - s.v1
    s["n_md"] = 2 * np.maximum(s.v1, s.v2) - 1
    return s


def md5(s):
    """Séries completas de melhor de cinco, com a chance de t1 pelo Elo antes da série."""
    m = s[(s.n_md == 5)].copy()
    m["P1"] = p_serie(p_jogo(m.e1, m.e2), 5)
    m["t1_venceu"] = (m.v1 > m.v2).astype(int)
    return m


def calibracao_logistica(P, y):
    """Ajusta P(y=1) = sigma(a + b logit(P)). b < 1: previsões confiantes demais; b > 1: tímidas demais."""
    z = np.log(P / (1 - P))

    def nll(th):
        q = 1 / (1 + np.exp(-(th[0] + th[1] * z)))
        q = np.clip(q, 1e-12, 1 - 1e-12)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))

    r = optimize.minimize(nll, [0.0, 1.0], method="BFGS")
    q = 1 / (1 + np.exp(-(r.x[0] + r.x[1] * z)))
    X = np.column_stack([np.ones_like(z), z])
    info = X.T @ (X * (q * (1 - q))[:, None])        # informação de Fisher (exata para a logística)
    return r.x[0], r.x[1], np.sqrt(np.diag(np.linalg.inv(info)))


def ajustar_elo(g, casa):
    """Grade de K e retenção: log-loss (bits) por jogo e por md5, no ajuste (2016-2021) e no teste (2022-2025)."""
    y = g.result_b.to_numpy()
    aj, te = g.year.isin(ANOS_AJUSTE).to_numpy(), g.year.isin(ANOS_TESTE).to_numpy()
    intl = g.league.isin(INTERNACIONAIS).to_numpy()
    linhas, previsoes = [], {}
    for K, ret in itertools.product(GRADE_K, GRADE_RET):
        _, ea, eb = elo_continuo(g, casa, K, ret)
        p = p_jogo(ea, eb)
        m = md5(series(g, ea, eb))
        maj, mte = m.ano.isin(ANOS_AJUSTE), m.ano.isin(ANOS_TESTE)
        linhas.append(dict(K=K, retencao=ret, md5_ajuste=int(maj.sum()),
                           logloss_ajuste=log_loss_bits(p[aj], y[aj]), logloss_teste=log_loss_bits(p[te], y[te]),
                           logloss_intl_ajuste=log_loss_bits(p[aj & intl], y[aj & intl]),
                           logloss_intl_teste=log_loss_bits(p[te & intl], y[te & intl]),
                           logloss_md5_ajuste=log_loss_bits(m.P1[maj], m.t1_venceu[maj]),
                           logloss_md5_teste=log_loss_bits(m.P1[mte], m.t1_venceu[mte])))
        previsoes[(K, ret)] = (ea, eb)
    grade = pd.DataFrame(linhas)
    # critério: a quantidade que a Parte 7 usa é a chance da SÉRIE, então vale a log-loss das md5 de 2016-2021
    # (a log-loss por jogo prefere K maior, mas aí a chance da série sai confiante demais)
    melhor = grade.loc[grade.logloss_md5_ajuste.idxmin()]
    grade["bits_a_mais"] = (grade.logloss_md5_ajuste - melhor.logloss_md5_ajuste) * grade.md5_ajuste
    grade["compativel"] = grade.bits_a_mais <= TOLERANCIA_BITS
    return grade, (int(melhor.K), float(melhor.retencao)), previsoes


# --------------------------------------------------------------------------- #
# T1
# --------------------------------------------------------------------------- #
def inicio_mundial(T, casa, y):
    """Primeiro jogo da 'WLDs' entre times de ligas de origem diferentes (exclui as seletivas regionais)."""
    g = _jogos(T, ["WLDs"], [y])
    cb = [casa.get((y, k), "?") for k in g.teamname_b]
    cr = [casa.get((y, k), "!") for k in g.teamname_r]
    return g.loc[np.array(cb) != np.array(cr), "date"].min()


def series_do_time(s, y, time=TIME):
    """Séries do time na 'WLDs' do ano, do ponto de vista do time."""
    x = s[(s.ano == y) & (s.liga == "WLDs") & ((s.t1 == time) | (s.t2 == time))].copy()
    eh1 = x.t1 == time
    x["rival"] = np.where(eh1, x.t2, x.t1)
    x["vt"] = np.where(eh1, x.v1, x.v2)
    x["vr"] = np.where(eh1, x.v2, x.v1)
    x["e_time"] = np.where(eh1, x.e1, x.e2)
    x["e_rival"] = np.where(eh1, x.e2, x.e1)
    return x.sort_values("inicio").reset_index(drop=True)


def participantes_mundial(T, casa, y):
    g = _jogos(T, ["WLDs"], [y])
    g = g[g.date >= inicio_mundial(T, casa, y)]
    return set(g.teamname_b) | set(g.teamname_r)


def surpresas(T, g, casa, K, ret):
    """Séries eliminatórias (md5) da T1 com o Elo (K, ret); comparação com o Elo que recomeça todo ano."""
    inicios = {y: inicio_mundial(T, casa, y) for y in ANOS}
    fotos, ea2, eb2 = elo_continuo(g, casa, K, ret, cortes=list(inicios.values()))
    s = series(g, ea2, eb2)
    linhas, rank = [], []
    for y in ANOS:
        ini = inicios[y]
        E0 = fotos[ini]
        part = participantes_mundial(T, casa, y)
        top = sorted(((k, v) for k, v in E0.items() if k in part), key=lambda kv: -kv[1])
        for pos, (k, v) in enumerate(top, 1):
            rank.append(dict(ano=y, posicao=pos, time=k, elo_pre_mundial=round(v), participantes=len(top)))
        ga = _jogos(T, ligas_elo(T, casa), [y])
        st = series_do_time(s, y)
        st = st[st.n_md == 5]
        chaves = list(zip(st.ano, st.rival))
        if len(set(chaves)) != len(chaves):
            raise ValueError(f"duas md5 contra o mesmo rival em {y}: a tabela FASE não distingue")
        for _, x in st.iterrows():
            venceu = x.vt > x.vr
            cortes = [("antes da série", x.e_time, x.e_rival)]
            if x.inicio >= ini:                     # a seletiva regional acontece antes do Mundial
                cortes.insert(0, ("antes do Mundial", E0.get(TIME, 1500.0), E0.get(x.rival, 1500.0)))
            Ea = elo_anual(ga, x.inicio)
            P_anual = p_serie(p_jogo(Ea.get(TIME, 1500.0), Ea.get(x.rival, 1500.0)), 5)
            for momento, et, er in cortes:
                P = float(p_serie(p_jogo(et, er), 5))
                pobs = P if venceu else 1 - P
                pobs_a = P_anual if venceu else 1 - P_anual
                linhas.append(dict(ano=y, fase=FASE.get((y, x.rival), "?"), rival=x.rival, momento=momento,
                                   placar=f"{x.vt}-{x.vr}", elo_T1=round(et), elo_rival=round(er),
                                   p_jogo=float(p_jogo(et, er)), p_serie_T1=P, T1_venceu=bool(venceu),
                                   surpresa_bits=-log2(pobs), entropia_bits=float(h2(P)),
                                   p_serie_T1_elo_anual=float(P_anual), surpresa_bits_elo_anual=-log2(pobs_a),
                                   inicio_serie=x.inicio))
    return pd.DataFrame(linhas), pd.DataFrame(rank)


def p_valor_campanha(P_venceu, s_obs):
    """P(surpresa da campanha >= s_obs) se o mundo seguisse o modelo: enumera os 2^n resultados das séries
    (chances fixas, uma aproximação: na realidade o rival seguinte depende dos resultados)."""
    tot = 0.0
    for r in itertools.product((0, 1), repeat=len(P_venceu)):
        pr, s = 1.0, 0.0
        for ri, p in zip(r, P_venceu):
            q = p if ri else 1 - p
            pr *= q
            s -= log2(q)
        if s >= s_obs - 1e-9:
            tot += pr
    return tot


def campanhas(sp):
    """Surpresa acumulada das md5 no Mundial (play-in e mata-mata; a fase suíça, de md1 e md3, fica fora)."""
    s = sp[(sp.momento == "antes da série") & ~sp.fase.str.startswith("seletiva")]
    out = []
    for y, x in s.groupby("ano"):
        P = x.p_serie_T1.to_numpy()
        var = float(np.sum(P * (1 - P) * np.log2(P / (1 - P)) ** 2))
        st = float(x.surpresa_bits.sum())
        out.append(dict(ano=y, series=len(x), surpresa_total_bits=st, entropia_total_bits=float(x.entropia_bits.sum()),
                        dp_bits=np.sqrt(var), campea=bool(x.T1_venceu.all()),
                        p_do_que_aconteceu=2.0 ** -st,          # surpresas somam = probabilidades multiplicam
                        p_valor_modelo=p_valor_campanha(P, st)))
    return pd.DataFrame(out)


def sensibilidade(g, grade, previsoes):
    """Surpresas-chave da T1 em cada ponto da grade de K e retenção."""
    linhas = []
    for (K, ret), (ea, eb) in previsoes.items():
        s = series(g, ea, eb)
        for y in ANOS:
            st = series_do_time(s, y)
            st = st[(st.n_md == 5)]
            for _, x in st.iterrows():
                fase = FASE.get((y, x.rival), "?")
                if fase.startswith("seletiva"):
                    continue
                P = float(p_serie(p_jogo(x.e_time, x.e_rival), 5))
                linhas.append(dict(K=K, retencao=ret, ano=y, fase=fase, rival=x.rival, p_serie_T1=P,
                                   surpresa_bits=-log2(P if x.vt > x.vr else 1 - P)))
    return pd.DataFrame(linhas).merge(grade[["K", "retencao", "bits_a_mais", "compativel"]], on=["K", "retencao"])


def validacao(g, previsoes, best):
    """Quanto o Elo escolhido informa e se a chance da série é calibrada (anos de ajuste e de teste)."""
    ea, eb = previsoes[best]
    y = g.result_b.to_numpy()
    p = p_jogo(ea, eb)
    m = md5(series(g, ea, eb))
    linhas, bins = [], []
    for nome, anos in (("ajuste 2016-2021", ANOS_AJUSTE), ("teste 2022-2025", ANOS_TESTE)):
        mk = g.year.isin(anos).to_numpy()
        x = m[m.ano.isin(anos)]
        xi = x[x.liga.isin(INTERNACIONAIS)]
        a, b, se = calibracao_logistica(x.P1.to_numpy(), x.t1_venceu.to_numpy())
        ll = log_loss_bits(p[mk], y[mk])
        hv = float(h2(y[mk].mean()))
        linhas.append(dict(periodo=nome, jogos=int(mk.sum()), H_V_bits=hv, logloss_jogo_bits=ll,
                           I_elo_V_min_bits=hv - ll, md5=len(x), logloss_md5_bits=log_loss_bits(x.P1, x.t1_venceu),
                           md5_internacionais=len(xi),
                           logloss_md5_intl_bits=log_loss_bits(xi.P1, xi.t1_venceu),
                           calib_intercepto=a, calib_inclinacao=b, calib_inclinacao_ep=se[1]))
        f = np.maximum(x.P1, 1 - x.P1)                     # chance do favorito
        ok = np.where(x.P1 >= .5, x.t1_venceu, 1 - x.t1_venceu)
        z = pd.DataFrame({"f": f, "ok": ok}).groupby(pd.cut(f, [.5, .6, .7, .8, .9, 1.0]), observed=True)
        for faixa, q in z:
            bins.append(dict(periodo=nome, faixa=str(faixa), series=len(q), chance_prevista=q.f.mean(),
                             frequencia_observada=q.ok.mean()))
    return pd.DataFrame(linhas), pd.DataFrame(bins)


# --------------------------------------------------------------------------- #
def volcano(raw):
    P = raw[(raw.position != "team") & (raw.league == "LCK") & raw.playername.notna() & (raw.playoffs == 0)
            & raw.year.isin(ANOS)].copy()
    P["kda"] = (P.kills + P.assists) / P.deaths.clip(lower=1)
    out = []
    for y in ANOS:
        d = P[P.year == y]
        rows = []
        for (pl, pos, tm), g in d.groupby(["playername", "position", "teamname"]):
            if len(g) < 30:
                continue
            rest = d[(d.position == pos) & (d.playername != pl)].kda
            diff = g.kda.mean() - rest.mean()
            sd = np.sqrt((g.kda.var() + rest.var()) / 2)
            rows.append(dict(ano=y, jogador=pl, pos=pos, time=tm, n=len(g), kda=g.kda.mean(), dif=diff,
                             d=diff / sd, p=stats.mannwhitneyu(g.kda, rest).pvalue))
        r = pd.DataFrame(rows)
        r["nlp"] = -np.log10(r.p.clip(lower=1e-300))
        r["bonferroni"] = r.p < 0.05 / len(r)
        out.append(r)
    return pd.concat(out, ignore_index=True)


def resumo_volcano(V):
    rows = []
    for y in ANOS:
        r = V[V.ano == y]
        for tm in [TIME] + DESTAQUE[y]:
            s = r[r.time == tm]
            rows.append(dict(ano=y, time=tm, jogadores=len(s), d_medio=s.d.mean(),
                             acima_bonferroni=int((s.bonferroni & (s.d > 0)).sum()),
                             abaixo_de_zero=int((s.d < 0).sum())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def _figuras(sp, V, grade, best, bins, out):
    # (a) surpresa das séries eliminatórias
    s = sp[sp.momento == "antes da série"].reset_index(drop=True)
    sigla = {"Royal Never Give Up": "RNG", "JD Gaming": "JDG", "Kiwoom DRX": "DRX", "LNG Esports": "LNG",
             "Weibo Gaming": "WBG", "Dplus Kia": "DK", "KT Rolster": "KT", "Top Esports": "TES", "Gen.G": "GEN",
             "Bilibili Gaming": "BLG", "Invictus Gaming": "IG", "Anyone's Legend": "AL"}
    fase = {"quartas": "QF", "semi": "SF", "final": "F", "seletiva LCK": "sel.", "play-in": "PI"}
    fig, ax = plt.subplots(figsize=(12, 4.8))
    x = np.arange(len(s))
    cor = np.where(s.T1_venceu, "#2b6cb0", "#c53030")
    ax.bar(x, s.surpresa_bits, color=cor, alpha=.9, label="surpresa do resultado, −log₂ P(resultado)")
    ax.scatter(x, s.entropia_bits, color="k", marker="_", s=400, zorder=3, label="surpresa média esperada, H(P)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\n{fase.get(f, f)} {sigla.get(r, r)}\n{p}" for a, f, r, p in zip(s.ano, s.fase, s.rival, s.placar)],
                       fontsize=8)
    for xi, (pp, b) in enumerate(zip(s.p_serie_T1, s.surpresa_bits)):
        ax.text(xi, b + .05, f"{pp:.0%}", ha="center", fontsize=8)
    ax.set_xlabel("ano, fase (sel. = seletiva, PI = play-in, QF = quartas, SF = semi, F = final), rival e placar da T1; "
                  "acima da barra: P(T1 vencer) antes da série", fontsize=8)
    ax.set_ylabel("bits")
    ax.set_title("T1 no Mundial: surpresa de cada série eliminatória (azul = T1 venceu; vermelho = perdeu)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=.25, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "parte7_surpresa_series.png"), dpi=150)
    plt.close()

    # (b) volcano 2x2
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    cores = {TIME: "#d62728", "Kiwoom DRX": "#1f77b4", "Gen.G": "#ff7f0e", "KT Rolster": "#6b46c1"}
    for a, y in zip(axs.ravel(), ANOS):
        r = V[V.ano == y]
        a.scatter(r.d, r.nlp, c="#bbbbbb", s=24)
        for tm in [TIME] + DESTAQUE[y]:
            q = r[r.time == tm]
            a.scatter(q.d, q.nlp, c=cores.get(tm, "k"), s=60, label=tm, edgecolor="k")
            for _, z in q.iterrows():
                a.annotate(z.jogador, (z.d, z.nlp), xytext=(4, 3), textcoords="offset points", fontsize=8)
        a.axhline(-np.log10(0.05 / len(r)), ls="--", c="gray", lw=.8)
        a.axvline(0, c="gray", lw=.8)
        a.set_title(f"LCK {y} (temporada regular)", fontsize=10)
        a.set_xlabel("KDA do jogador − KDA da posição (em desvios-padrão)", fontsize=8)
        a.set_ylabel("−log10(p)  [Mann-Whitney]", fontsize=8)
        a.legend(fontsize=8)
    fig.suptitle("Volcano plot: KDA de cada jogador contra os demais da mesma posição (tracejado = Bonferroni)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "parte7_volcano_kda.png"), dpi=150)
    plt.close()

    # (c) validação do Elo: grade de ajuste e calibração da chance da série
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    tons = plt.cm.viridis(np.linspace(0, .85, len(GRADE_RET)))
    for c, ret in zip(tons, GRADE_RET):
        q = grade[grade.retencao == ret]
        a1.plot(q.K, q.logloss_md5_ajuste, "o-", color=c, label=f"retenção {ret:g}")
    a1.scatter([best[0]], [grade[(grade.K == best[0]) & (grade.retencao == best[1])].logloss_md5_ajuste.iloc[0]],
               s=160, facecolors="none", edgecolors="k", zorder=3, label="escolhido")
    a1.set_xlabel("K (pontos por jogo)")
    a1.set_ylabel("log-loss das md5, 2016-2021 [bits]")
    a1.set_title("Escolha de K e da retenção anual", fontsize=10)
    a1.legend(fontsize=8)
    a1.grid(alpha=.25)
    for (nome, q), mk, dy in zip(bins.groupby("periodo", sort=False), ("o", "s"), (-11, 6)):
        a2.plot(q.chance_prevista, q.frequencia_observada, mk + "-", label=nome)
        for _, z in q.iterrows():
            a2.annotate(f"{z.series}", (z.chance_prevista, z.frequencia_observada), xytext=(5, dy),
                        textcoords="offset points", fontsize=7, color="gray")
    a2.plot([.5, 1], [.5, 1], "k--", lw=.8, label="calibração perfeita")
    a2.set_xlabel("chance prevista para o favorito (Elo, antes da série)")
    a2.set_ylabel("frequência com que o favorito venceu")
    a2.set_title("Calibração em todas as md5 da base (números = séries por faixa)", fontsize=10)
    a2.legend(fontsize=8)
    a2.grid(alpha=.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "parte7_validacao_elo.png"), dpi=150)
    plt.close()


def run(raw, out):
    os.makedirs(out, exist_ok=True)
    T = _times(raw)
    casa = _casas(T)
    ligas = ligas_elo(T, casa)
    g = _jogos(T, ligas)
    grade, best, previsoes = ajustar_elo(g, casa)
    val, bins = validacao(g, previsoes, best)
    sp, rank = surpresas(T, g, casa, *best)
    camp = campanhas(sp)
    sens = sensibilidade(g, grade, previsoes)
    V = volcano(raw)
    rv = resumo_volcano(V)
    sp.drop(columns="inicio_serie").to_csv(os.path.join(out, "parte7_surpresa_series.csv"), index=False)
    rank.to_csv(os.path.join(out, "parte7_elo_pre_mundial.csv"), index=False)
    camp.to_csv(os.path.join(out, "parte7_campanhas.csv"), index=False)
    grade.assign(escolhido=(grade.K == best[0]) & (grade.retencao == best[1])).to_csv(
        os.path.join(out, "parte7_elo_ajuste.csv"), index=False)
    val.to_csv(os.path.join(out, "parte7_validacao_elo.csv"), index=False)
    bins.to_csv(os.path.join(out, "parte7_calibracao_md5.csv"), index=False)
    sens.to_csv(os.path.join(out, "parte7_sensibilidade.csv"), index=False)
    pd.DataFrame({"liga": ligas}).to_csv(os.path.join(out, "parte7_ligas_elo.csv"), index=False)
    V.to_csv(os.path.join(out, "parte7_volcano_kda.csv"), index=False)
    rv.to_csv(os.path.join(out, "parte7_volcano_resumo.csv"), index=False)
    _figuras(sp, V, grade, best, bins, out)

    print(f"Ligas no Elo ({len(ligas)}):", ", ".join(ligas))
    print(f"\nElo escolhido: K = {best[0]}, retenção = {best[1]} (menor log-loss das md5 em 2016-2021)")
    print(val.round(4).to_string(index=False))
    print("\nInício do Mundial (1º jogo entre ligas diferentes):",
          {y: str(inicio_mundial(T, casa, y).date()) for y in ANOS})
    print("\nSéries eliminatórias da T1 (surpresa em bits):")
    print(sp.drop(columns="inicio_serie").round(3).to_string(index=False))
    print("\nCampanhas:")
    print(camp.round(3).to_string(index=False))
    viz = sens[sens.compativel]
    print("\nConfigurações compatíveis (até", TOLERANCIA_BITS, "bits a mais nas md5 de 2016-2021):")
    print(grade[grade.compativel][["K", "retencao", "bits_a_mais", "logloss_md5_teste"]].round(4).to_string(index=False))
    print("Faixa da surpresa de cada série e de cada campanha nessas configurações:")
    print(viz.groupby(["ano", "fase"]).surpresa_bits.agg(["min", "max"]).round(2).to_string())
    print(viz.groupby(["K", "retencao", "ano"]).surpresa_bits.sum().groupby("ano").agg(["min", "max"]).round(2).to_string())
    print("\nElo contínuo antes do Mundial (top 8 entre os participantes):")
    print(rank[rank.posicao <= 8].pivot(index="posicao", columns="ano", values="time").to_string())
    print("Posição da T1:", rank[rank.time == TIME][["ano", "posicao", "participantes", "elo_pre_mundial"]].to_string(index=False))
    print("\nVolcano (resumo por time):")
    print(rv.round(3).to_string(index=False))
    return sp, camp, rank, V, rv
