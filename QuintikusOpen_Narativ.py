import numpy as np
import time
import re
import random
import os
import sys
import unicodedata
from collections import Counter

PASTA = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

# ══════════════════════════════════════════════════════════════════════════
#  MODELOS DE ARQUIVO: criados sozinhos na 1ª execução, só se não existirem.
#  Depois disso o código NÃO usa mais nada daqui: tudo vem dos .txt.
#
#  PADRÃO DE LEITURA (igual em todos os arquivos):
#    # comentário            -> ignorado
#    [tag]                   -> abre a seção; as linhas seguintes pertencem a ela
#    [tag] frase             -> frase solta dessa tag (não muda a seção atual)
#    frase                   -> vai para a seção aberta ([geral] se nenhuma)
#    cada linha = 1 frase; linhas em branco não contam; duplicadas são removidas
# ══════════════════════════════════════════════════════════════════════════
TEMPLATES = {
"lexico.txt": """# LÉXICO: palavra peso   (peso de -1.0 sombrio até +1.0 feliz; sem peso = 0)
# Cada [tag] é um sentimento. Criou uma seção nova? Ela vira sentimento do modelo.
# Pode separar por vírgula ou por linha. Plural/variações simples são reconhecidos.
# [neutro] só dá peso (humor), não vota em sentimento.
[morte]
morte -1.0, cadáver -1.0, assassinato -1.0, massacre -1.0, assassino -0.9
matou -0.9, luto -0.8, linchamento -0.9
[odio]
ódio -0.9, raiva -0.8, vingança -0.9, fúria -0.9, rancor -0.8, inveja -0.7, ciúme -0.6
[medo]
medo -0.7, pavor -0.9, terror -0.9, horror -0.9, desespero -0.8
assombração -0.7, fantasma -0.5
[sangue]
sangue -0.7, faca -0.8, punhal -0.8, ferida -0.6
[tristeza]
tristeza -0.7, choro -0.6, lágrima -0.6, dor -0.7, solidão -0.6, saudade -0.3
[amor]
amor 0.9, beijo 0.9, afeto 0.8, querido 0.7, ternura 0.8, abraço 0.8, perdão 0.8
[riso]
riso 0.8, gargalhada 0.8, sorriso 0.8, alegria 0.8, felicidade 0.9
[esperanca]
esperança 0.7, paz 0.9
[duvida]
dúvida -0.1, talvez, mistério -0.1, suspeita -0.2, incerteza -0.2
[neutro]
traição -0.8, falsidade -0.7, sol 0.7, vida 0.6, silêncio -0.1
""",
"pontes.txt": """# PONTES: o narrador abre cada trecho com uma destas. [geral] serve para qualquer cena.
# Se a cena tem uma emoção forte, as pontes dessa tag entram no sorteio junto com as [geral].
[geral]
O fato bizarro é que
Eu podia jurar que
Gente, escuta essa:
[medo]
Me arrepio só de contar:
[amor]
Aí vem a parte bonita:
[odio]
E o clima azedou quando
[duvida]
Ninguém tinha certeza, mas
[tristeza]
Com o coração apertado, conto que
""",
"reacoes.txt": """# REAÇÕES: comentários do narrador depois de um trecho. [virada] = interjeição de reviravolta.
[geral]
(Cinema puro...)
(O bicho vai pegar!)
(Arrepiei aqui.)
[medo]
(Fechei a porta só de ouvir.)
[morte]
(Ai, ai, ai...)
[sangue]
(Que cena pesada.)
[odio]
(O clima pesou.)
[amor]
(Que coisa linda...)
(Deu um nó na garganta.)
[riso]
(Até eu ri aqui.)
[duvida]
(Hmm... tem coisa aí.)
[tristeza]
(Deu um aperto no peito.)
[esperanca]
(Respirei aliviado.)
[virada]
Espera!
Gente do céu...
Peraí, virou o jogo...
""",
"final.txt": """# FINAL: frases do pensamento final. O modelo descobre o sentimento que mais apareceu na história,
# sorteia N frases só dessa tag (N fica no estilo.txt) e nunca repete. Ponha quantas quiser.
# Frases com palavras que aparecem na história têm mais chance de ser escolhidas.
# [geral] entra quando a tag dominante tiver menos frases que o necessário.
[geral]
E assim a história seguiu o seu caminho.
Toda história termina onde a próxima começa.
[odio]
O ódio é uma brasa que queima primeiro quem a segura.
Quem planta rancor colhe uma casa vazia.
Nenhuma vingança devolveu o que foi perdido.
[medo]
O medo não bate na porta: ele já mora dentro da casa.
Todo mundo tem medo; a diferença é o que faz com ele.
O escuro nunca foi o problema, e sim o que a gente imagina nele.
[morte]
A morte passa, mas deixa o nome de quem ficou.
No fim, só a lembrança ainda caminha pelas ruas.
Quem se foi continua nas histórias que a gente insiste em contar.
[amor]
No fim, o amor foi a única coisa que não precisou de explicação.
Amar é continuar ali, mesmo depois de tudo.
Se sobrou algo de bom, foi o carinho que ninguém conseguiu tirar.
[riso]
Rir foi o jeito que a vida achou de dizer: ainda estamos aqui.
Uma boa gargalhada limpa a alma melhor que qualquer sermão.
O riso volta sempre, tímido no começo, depois inteiro.
[sangue]
O sangue seca, mas a marca fica no chão e na memória.
Toda ferida fecha, só que cada uma conta a sua história.
Aquela mancha ensinou mais do que mil palavras.
[duvida]
O mistério sobreviveu ao tempo.
Algumas perguntas ficam sem resposta, e a gente aprende a conviver com elas.
Talvez a dúvida seja a parte mais honesta da história.
[tristeza]
A tristeza é pesada, mas mostra o tamanho do que a gente amou.
Chorar também é um jeito de seguir em frente.
A dor passa devagar, como a chuva que ninguém consegue apressar.
[esperanca]
Depois da tempestade, o sol sempre volta, tímido, mas volta.
A esperança é teimosa: renasce até onde ninguém regou.
No fim, recomeçar também é uma forma de coragem.
""",
"estilo.txt": """# ESTILO: chave = valor   (apague a linha para voltar ao padrão)
n_final = 3            # quantas frases no pensamento final
prob_ponte = 0.6       # chance de abrir um trecho com ponte
prob_reacao = 0.15     # chance base de reação (sobe com a intensidade da cena)
limiar_virada = 0.9    # tamanho do salto de emoção que conta como reviravolta
vel_lenta = 0.028      # segundos por letra em cena calma
vel_rapida = 0.012     # segundos por letra em cena tensa
limite_final = 280     # máximo de letras por frase do final
lembrar = sim          # sim = não repete frase nem entre execuções (usa memoria.txt)
""",
}

ESTILO_PADRAO = {"n_final": 3, "prob_ponte": 0.6, "prob_reacao": 0.15, "limiar_virada": 0.9,
                 "vel_lenta": 0.028, "vel_rapida": 0.012, "limite_final": 280, "lembrar": True}

IGNORAR = set("""ainda mesmo sempre outra outro quando depois entre sobre antes entao porque aquela aquele
naquela naquele nenhum ninguem apenas agora seria teria havia estava estavam tinha tinham fazer tanto
tanta algum alguma dessa desse aquilo mesma muito muita muitos muitas pouco quase cada todos todas assim
nunca ainda dentro fora ponto""".split())


class LNM_Quintikus:
    def __init__(self, escala_tempo=1.0, n_final=None):
        self.escala_tempo = escala_tempo   # 1.0 normal | 0.5 mais rápido | 0 sem espera
        self.avisos = []
        self.dataset = []
        self.mood, self.arousal = 0.0, 0.3
        self.decaimento = 0.8
        self.signature = "LNM-VEGAS-V21"
        self.relatorio = {}
        self.chaves_hist, self.humor_final = set(), 0.0
        self.cronometro_emocional = Counter()
        self.ultimo = {}

        self.estilo = self._carregar_estilo()
        if n_final is not None:
            self.estilo["n_final"] = n_final
        self._carregar_lexico()
        validas = set(self.tags) | {"geral", "virada"}
        self.pontes = self._ler_secoes("pontes.txt", validas)
        self.reacoes = self._ler_secoes("reacoes.txt", validas)
        self.finais = self._ler_secoes("final.txt", validas)
        self.memoria = self._carregar_memoria() if self.estilo["lembrar"] else {}
        for a in self.avisos:
            print("[aviso]", a)

    # ------------------------------------------------------------ leitura dos txt
    @staticmethod
    def _norm(p):
        p = unicodedata.normalize("NFD", p.lower())
        return "".join(c for c in p if unicodedata.category(c) != "Mn")

    def _texto(self, nome):
        """Lê o arquivo (pasta do script, depois pasta atual). Se não existir, cria o modelo."""
        for base in (PASTA, os.getcwd()):
            caminho = os.path.join(base, nome)
            if os.path.exists(caminho):
                with open(caminho, "r", encoding="utf-8-sig") as f:
                    return f.read()
        try:
            with open(os.path.join(PASTA, nome), "w", encoding="utf-8") as f:
                f.write(TEMPLATES[nome])
            self.avisos.append(f"{nome} não existia: criei um modelo para você editar.")
        except OSError:
            pass
        return TEMPLATES[nome]

    def _ler_secoes(self, nome, validas=None, virgulas=False):
        """Padrão único de leitura -> {tag: [linhas sem repetição]}."""
        secoes, atual, desconhecidas = {}, "geral", set()
        for linha in self._texto(nome).splitlines():
            l = linha.strip()
            if not l or l.startswith("#"):
                continue
            m = re.match(r"\[([^\]]+)\]\s*(.*)$", l)
            if m:
                tag, resto = self._norm(m.group(1).strip()), m.group(2).strip()
                if validas is not None and tag not in validas:
                    desconhecidas.add(tag)
                    if not resto:
                        atual = None
                    continue
                if not resto:
                    atual = tag
                    secoes.setdefault(tag, [])
                    continue
                alvo, itens = tag, [resto]
            else:
                if atual is None:
                    continue
                alvo, itens = atual, [l]
            if virgulas:
                itens = [x.strip() for it in itens for x in re.split(r"[,;]", it) if x.strip()]
            lista = secoes.setdefault(alvo, [])
            for it in itens:
                if it not in lista:
                    lista.append(it)
        if desconhecidas:
            self.avisos.append(f"{nome}: tags sem palavras no lexico.txt foram ignoradas: "
                               + ", ".join(sorted(desconhecidas)))
        return secoes

    def _carregar_estilo(self):
        e = dict(ESTILO_PADRAO)
        for linha in self._texto("estilo.txt").splitlines():
            l = linha.split("#")[0].strip()
            if "=" not in l:
                continue
            k, v = [x.strip() for x in l.split("=", 1)]
            if k not in e:
                continue
            try:
                if isinstance(ESTILO_PADRAO[k], bool):
                    e[k] = v.lower() in ("sim", "s", "true", "1")
                elif isinstance(ESTILO_PADRAO[k], int):
                    e[k] = int(float(v))
                else:
                    e[k] = float(v)
            except ValueError:
                self.avisos.append(f"estilo.txt: valor inválido em '{k}', usei o padrão.")
        return e

    def _carregar_lexico(self):
        secoes = self._ler_secoes("lexico.txt", None, virgulas=True)
        self.pesos, self.dna_tags, self.tags = {}, {}, []
        for tag, itens in secoes.items():
            if tag != "neutro":
                self.tags.append(tag)
            for item in itens:
                partes = item.split()
                palavra, peso = partes[0], 0.0
                if len(partes) > 1:
                    try:
                        peso = float(partes[1])
                    except ValueError:
                        self.avisos.append(f"lexico.txt: peso inválido em '{item}'.")
                k = self._norm(palavra)
                self.pesos[k] = peso
                if tag != "neutro":
                    self.dna_tags[k] = tag
        if not self.tags:
            self.tags = ["geral"]
        self.estado = np.zeros(len(self.tags))
        self.negadores = {"nao", "nunca", "jamais", "sem"}
        # raízes (beijo/beijos, morte/morto): só com 4+ letras, para não errar
        self.raizes = {}
        for k in set(self.pesos) | set(self.dna_tags):
            r = k.rstrip("aeos")
            if len(r) >= 4:
                self.raizes[r] = k

    def _carregar_memoria(self):
        mem = {}
        caminho = os.path.join(PASTA, "memoria.txt")
        if os.path.exists(caminho):
            with open(caminho, "r", encoding="utf-8-sig") as f:
                for linha in f:
                    if "\t" in linha:
                        g, frase = linha.rstrip("\n").split("\t", 1)
                        mem.setdefault(g, set()).add(frase)
        return mem

    def _salvar_memoria(self):
        if not self.estilo["lembrar"]:
            return
        try:
            with open(os.path.join(PASTA, "memoria.txt"), "w", encoding="utf-8") as f:
                for g, frases in self.memoria.items():
                    for fr in sorted(frases):
                        f.write(f"{g}\t{fr}\n")
        except OSError:
            pass

    # ------------------------------------------------------------ sorteio emergente
    def _sortear(self, grupo, pool, n=1, peso_fn=None):
        """Sorteia n itens sem repetir. Quando o grupo esgota, começa um ciclo novo
        (sem repetir o último). Com peso_fn, os candidatos mais afins saem com mais chance."""
        mem = self.memoria.setdefault(grupo, set())
        escolhidos = []
        for _ in range(n):
            livres = [p for p in pool if p not in mem and p not in escolhidos]
            if not livres:
                mem.clear()
                livres = [p for p in pool if p not in escolhidos and p != self.ultimo.get(grupo)]
                livres = livres or [p for p in pool if p not in escolhidos]
                if not livres:
                    break
            pesos = [peso_fn(p) if peso_fn else 1.0 for p in livres]
            item = random.choices(livres, weights=pesos, k=1)[0]
            escolhidos.append(item)
            mem.add(item)
            self.ultimo[grupo] = item
        return escolhidos

    def _peso_final(self, frase):
        """Analista: afinidade da frase com a história (palavras-chave + humor do fim)."""
        pals = {self._norm(w) for w in re.findall(r"\w+", frase)}
        afin = min(len(pals & self.chaves_hist), 3)
        v, _, _ = self._analisar(frase)
        casa = 1 - abs(float(np.tanh(v / 2)) - self.humor_final) / 2
        return 0.5 + afin + casa

    # ------------------------------------------------------------ análise
    def _chave(self, w):
        if w in self.pesos or w in self.dna_tags:
            return w
        if w.endswith("s") and (w[:-1] in self.pesos or w[:-1] in self.dna_tags):
            return w[:-1]
        r = w.rstrip("aeos")
        return self.raizes.get(r) if len(r) >= 4 else None

    def _analisar(self, texto):
        palavras = re.findall(r"\w+", self._norm(texto))
        v, intensidade, tags, ant = 0.0, 0.0, Counter(), ""
        for p in palavras:
            k = self._chave(p)
            if k:
                w = self.pesos.get(k, 0.0)
                if ant in self.negadores:
                    w *= -0.5
                v += w
                intensidade += max(abs(w), 0.25) if k in self.dna_tags else abs(w)
                if k in self.dna_tags:
                    tags[self.dna_tags[k]] += 1
            ant = p
        return v, float(np.clip(intensidade * 0.45, 0.1, 1.0)), tags

    def _atualizar_estado(self, tags, v, a):
        """Emoção emulada: estado com memória que esvazia + humor suavizado."""
        x = np.array([tags.get(t, 0) for t in self.tags], dtype=float)
        self.estado = self.decaimento * self.estado + x
        self.mood = 0.7 * self.mood + 0.3 * float(np.tanh(v / 2))
        self.arousal = 0.6 * self.arousal + 0.4 * a
        if self.estado.max() >= 0.5:
            return self.tags[int(np.argmax(self.estado))]
        return None

    def preparar_banco(self, banco):
        self.dataset = []
        self.estado = np.zeros(len(self.tags))
        self.cronometro_emocional.clear()
        self.mood, self.arousal = 0.0, 0.3
        sentencas = [s.strip() for s in re.split(r"(?<=[.!?;])\s+", banco.strip())
                     if len(s.strip()) > 5]
        for i in range(0, len(sentencas), 2):
            bloco = sentencas[i]
            if i + 1 < len(sentencas):
                bloco += " " + sentencas[i + 1]
            fim = "!" if bloco[-1] == "!" else "?" if bloco[-1] == "?" else "."
            bloco = bloco.rstrip(".!?;\"' ")
            v, a, tags = self._analisar(bloco)
            self.cronometro_emocional.update(tags)   # bloco neutro não vota
            emo = self._atualizar_estado(tags, v, a)
            pals = bloco.split()
            ponto = random.randint(len(pals) // 3, len(pals) // 2) if len(pals) > 3 else 1
            self.dataset.append({
                "s": " ".join(pals[:ponto]), "p": " ".join(pals[ponto:]), "fim": fim,
                "v": v, "vn": float(np.tanh(v / 2)), "a": a,
                "mood": self.mood, "emo": emo, "tags": tags,
            })
        self._analista(banco)

    # ------------------------------------------------------------ analista
    def _analista(self, banco):
        ds = self.dataset
        pals = [self._norm(w) for w in re.findall(r"\w+", banco)]
        temas = Counter(w for w in pals if len(w) >= 5 and w not in IGNORAR)
        nomes = Counter()
        for m in re.finditer(r"\b[A-ZÀ-Ý][a-zà-ÿ]{2,}\b", banco):
            ant = banco[:m.start()].rstrip()
            if ant and ant[-1] not in '.!?;:"“—':
                nomes[m.group()] += 1
        tercos = []
        for idx in np.array_split(np.arange(len(ds)), 3):
            c = Counter()
            for i in idx:
                c.update(ds[i]["tags"])
            tercos.append(c.most_common(1)[0][0] if c else "neutro")
        fim = [d["mood"] for d in ds[-max(1, len(ds) // 3):]]
        self.humor_final = float(np.mean(fim)) if fim else 0.0
        self.chaves_hist = {w for w, _ in temas.most_common(15)} | {self._norm(n) for n, c in nomes.items() if c >= 2}
        tenso = max(range(len(ds)), key=lambda i: ds[i]["a"]) if ds else None
        saltos = [abs(ds[i]["vn"] - ds[i - 1]["vn"]) for i in range(1, len(ds))]
        virada = (1 + int(np.argmax(saltos))) if saltos else None
        self.relatorio = {
            "tercos": tercos,
            "nomes": [n for n, c in nomes.most_common(3) if c >= 2],
            "temas": [w for w, _ in temas.most_common(5)],
            "tenso": tenso, "virada": virada,
        }

    def _trecho(self, i):
        if i is None:
            return "-"
        d = self.dataset[i]
        return '"' + " ".join((d["s"] + " " + d["p"]).split()[:9]) + '…"'

    # ------------------------------------------------------------ arco emocional
    def _arco(self):
        """Classifica o arco da história (Reagan et al., 2016) pelo humor suavizado."""
        serie = [d["mood"] for d in self.dataset]
        if len(serie) < 5:
            return "Linha plana", serie
        seg = [float(s.mean()) for s in np.array_split(serie, 5)]
        sinais = []
        for x, y in zip(seg, seg[1:]):
            d = y - x
            s = 1 if d > 0.08 else -1 if d < -0.08 else 0
            if s and (not sinais or sinais[-1] != s):
                sinais.append(s)
        nomes = {(1,): "Subida", (-1,): "Queda", (-1, 1): "Homem no buraco",
                 (1, -1): "Ícaro", (1, -1, 1): "Cinderela", (-1, 1, -1): "Édipo"}
        if not sinais:
            return "Linha plana", serie
        return nomes.get(tuple(sinais), "Arco misto"), serie

    @staticmethod
    def _spark(serie, largura=40):
        if not serie:
            return ""
        m = [float(p.mean()) for p in np.array_split(serie, min(largura, len(serie)))]
        lo, hi = min(m), max(m)
        barras = "▁▂▃▄▅▆▇█"
        if hi - lo < 1e-9:
            return barras[3] * len(m)
        return "".join(barras[int((x - lo) / (hi - lo) * 7)] for x in m)

    # ------------------------------------------------------------ narração
    def _espera(self, t):
        if self.escala_tempo > 0:
            time.sleep(t * self.escala_tempo)

    def typewriter(self, texto, velocidade_base):
        for char in texto:
            print(char, end="", flush=True)
            t = random.uniform(velocidade_base, velocidade_base + 0.01)
            if char == ",":
                t += 0.2
            elif char in ".!?":
                t += 0.4
            self._espera(t)

    def _pool(self, fonte, emo):
        return (fonte.get(emo, []) if emo else []) + fonte.get("geral", [])

    def narrar(self):
        e = self.estilo
        nome_arco, serie = self._arco()
        print("\n" + "═" * 25 + "\n Quintikus[LNM-NARATIV] \n " + "═" * 25)
        print(f" Arco emocional: {nome_arco}\n {self._spark(serie)}\n")
        ant_vn = 0.0
        try:
            for fato in self.dataset:
                if abs(fato["vn"] - ant_vn) > e["limiar_virada"]:
                    inter = self._sortear("virada", self.reacoes.get("virada", []))
                    if inter:
                        print(f"\n[ ! ] {inter[0]}\n")
                ant_vn = fato["vn"]

                prefixo = ""
                if random.random() < e["prob_ponte"]:
                    p = self._sortear("ponte", self._pool(self.pontes, fato["emo"]))
                    prefixo = p[0] + " " if p else ""

                texto = f"{prefixo}{fato['s']}... {fato['p']}{fato['fim']}"
                self.typewriter(texto, e["vel_lenta"] - (e["vel_lenta"] - e["vel_rapida"]) * fato["a"])
                print("\n")

                if fato["emo"] and random.random() < e["prob_reacao"] + 0.5 * fato["a"]:
                    r = self._sortear("reacao", self._pool(self.reacoes, fato["emo"]))
                    if r:
                        print(r[0] + "\n")
                self._espera(0.6)
        except KeyboardInterrupt:
            print("\n\n[ ... pulando para o final ... ]")
        self._concluir()

    # ------------------------------------------------------------ final
    def _dominante(self):
        votos = {t: c for t, c in self.cronometro_emocional.items() if c > 0}
        return max(votos, key=votos.get) if votos else "geral"

    @staticmethod
    def _cortar(f, limite):
        if len(f) <= limite:
            return f
        corte = f[:limite]
        ponto = max(corte.rfind("."), corte.rfind("!"), corte.rfind("?"))
        return corte[:ponto + 1] if ponto > 40 else corte.rstrip() + "…"

    def _concluir(self):
        n = self.estilo["n_final"]
        dom = self._dominante()
        frases = self._sortear("final", self.finais.get(dom, []), n, self._peso_final)
        if len(frases) < n:   # tag com poucas frases: completa com [geral]
            extra = [f for f in self.finais.get("geral", []) if f not in frases]
            frases += self._sortear("final", extra, n - len(frases), self._peso_final)
        frases = [self._cortar(f, self.estilo["limite_final"]) for f in frases] or ["O fim chegou."]
        print("\n" + "=" * 60)
        print(f" [ PENSAMENTO FINAL: {len(frases)} frases de {dom.upper()} ]")
        print("=" * 60 + "\n")
        self.typewriter(" ".join(frases), 0.035)
        self._salvar_memoria()
        self._imprimir_analista(dom)

    def _imprimir_analista(self, dom):
        r = self.relatorio
        nome_arco, serie = self._arco()
        dna = {k: int(v) for k, v in self.cronometro_emocional.most_common()}
        print("\n\n" + "─" * 22 + " ANALISTA " + "─" * 22)
        print(f"Arco: {nome_arco}  {self._spark(serie)}")
        if r.get("tercos"):
            print("Começo: {} | Meio: {} | Fim: {}".format(*r["tercos"]))
        if r.get("nomes"):
            print("Personagens:", ", ".join(r["nomes"]))
        if r.get("temas"):
            print("Temas:", ", ".join(r["temas"]))
        print("Cena mais intensa:", self._trecho(r.get("tenso")))
        print("Virada mais forte:", self._trecho(r.get("virada")))
        print("─" * 54 + f"\n({self.signature} | dominante: {dom} | DNA: {dna})")


# --- START ---
BANCO_EXEMPLO = """
Era uma manhã de sol radiante, daquelas que fazem a vida parecer um presente. O riso das crianças brincando na praça ecoava como música, e o beijo de Clara e Pedro no coreto selava um amor que todos julgavam eterno. A felicidade pairava no ar, misturada ao perfume das flores do jardim de Dona Marlene. Os velhos sorriam, os cachorros latiam de alegria, e até o padre José, do alto da igreja, abençoava a união com uma gargalhada gostosa. A esperança era tanta que ninguém desconfiava da sombra que se aproximava.

Mas a inveja, essa serpente silenciosa, já havia feito ninho no coração de Vilela. Ele observava o casal com um ciúme doentio, e seus olhos faiscavam de ódio a cada abraço alheio. A falsidade vestia-se de amizade, e a traição foi arquitetada numa noite sem lua, regada a vinho barato e promessas de vingança. Ninguém na vila sabia, mas a faca já estava sendo afiada.

Naquela sexta-feira, o céu escureceu de repente. O vento trouxe um cheiro de chuva e de desgraça. Clara encontrou Pedro caído na sala, o sangue manchando o tapete persa. Um cadáver. A cena era de um pavor indescritível; as paredes tinham respingos vermelhos, e uma arma branca — um punhal de cabo de marfim — jazia ao lado do corpo. O grito de Clara congelou a cidade. O medo tomou conta de cada casa, e as pessoas trancaram as portas com desespero. A tristeza foi um manto pesado, e o choro correu solto. Até os sinos da igreja pareciam soluçar.

A investigação caiu nas mãos do delegado Romão, mas as provas eram confusas. As pistas apontavam para todos os lados, e a dúvida se instalou como uma névoa espessa. Quem matou Pedro? Teria sido Vilela, o amigo de infância? Ou seria uma vingança de algum desafeto secreto? A cada dia, uma nova suspeita, uma nova carta anônima, um novo rumor. A cidade dividiu-se entre a certeza e a incerteza, e o medo da verdade era tão grande quanto o medo da mentira. O velho padre dizia: "A verdade virá à luz", mas as sombras pareciam mais fortes.

A viúva Clara, consumida pela solidão e pela desconfiança, começou a ver o fantasma do noivo em cada canto escuro. As noites eram de terror: vultos, sussurros, portas rangendo. O sobrado dos Pereira virou uma assombração, e o pavor aumentava a cada hora. Mas a curiosidade de um jornalista forasteiro trouxe uma reviravolta: ele descobriu bilhetes antigos, manchados de ódio, escondidos no baú de Vilela. A caligrafia era do próprio Vilela, confessando um amor doentio por Clara e jurando destruir Pedro.

A revelação foi um choque sísmico. O júri se reuniu em praça pública, e a máscara caiu. Vilela, encurralado, confessou o assassinato com uma frieza que arrepiou até o carrasco mais sádico. A raiva da multidão era uma fúria coletiva; queriam linchamento. Mas a lei prevaleceu, e a cela fria foi seu novo lar. A cidade respirou, mas a dor ainda latejava.

Foi então que, do fundo da escuridão, brotou uma inesperada esperança. Uma carta de Vilela, já na prisão, pedia perdão. Não um perdão qualquer — uma súplica encharcada de lágrimas e arrependimento verdadeiro. E o mais surpreendente: Clara, depois de meses de luto e reflexão, decidiu perdoá-lo. O perdão foi um ato de coragem que ninguém esperava. A cena no presídio foi de uma ternura dilacerante: ela abraçou o assassino do próprio noivo, dizendo que o ódio não traria Pedro de volta.

A partir desse instante, a cidade começou a curar-se. As flores voltaram a brotar no jardim, e o riso, tímido no início, retomou seu lugar. As crianças fizeram uma peça de teatro sobre o "poder do amor", e a plateia riu e chorou. A páscoa foi celebrada com abraços longos, e o beijo da paz na missa teve gosto de reconciliação. A esperança renasceu, e até a figueira centenária deu frutos mais doces.

No fim, a história de Clara e Pedro (e Vilela) virou lenda: um conto sobre a fragilidade da vida, a força do perdão e a certeza de que, mesmo após o sangue e o pavor, o amor pode ser reconstruído. A vida seguiu, com suas ironias e surpresas, mas agora com uma sabedoria nova. O último suspiro foi uma gargalhada geral, daquelas que limpam a alma.

A dúvida, essa velha companheira, ainda sussurra em noites de insônia: "Será que foi justo?" Mas a cidade aprendeu a conviver com a pergunta sem resposta, pois a única certeza é que o sol sempre volta depois da tempestade.
"""

if __name__ == "__main__":
    qn = LNM_Quintikus()
    # uso: python QuintikusOpen_Narativ.py [historia.txt]
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r", encoding="utf-8-sig") as f:
            banco = f.read()
    else:
        banco = BANCO_EXEMPLO
    qn.preparar_banco(banco)
    qn.narrar()
