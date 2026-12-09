"""
UAR (unweighted average recall): media dei recall delle singole classi, senza
pesarle per la loro frequenza:

           1    C      TP_c
    UAR = ---   Σ   -----------
           C   c=1  TP_c + FN_c

con C il numero di classi, TP_c e FN_c i veri positivi e i falsi negativi della
classe c.

Valuta un modello di classificazione delle emozioni (default:
j-hartmann/emotion-english-distilroberta-base, si cambia con --modello) su uno
di quattro dataset (solo testo, inglese), frase per frase e senza contesto.

Modelli provati e dataset visti in addestramento (il risultato su quei dataset
non dice nulla sulla generalizzazione):
  j-hartmann/emotion-english-distilroberta-base  7 etichette (anger, disgust, fear,
      joy, neutral, sadness, surprise); addestrato anche su MELD e sull'Emotions
      dataset -> i dataset davvero nuovi sono dailydialog e headlines.
      Non ha "love": su emotion quella classe non viene mai predetta.
  boltuix/bert-emotion  13 etichette; la scheda nomina solo dati "custom" e
      "chatgpt", ma etichette e risultati fanno pensare che abbia visto anche
      l'Emotions dataset.

Dataset (file da mettere nella cartella da cui si lancia lo script):
  meld         test_sent_emo.csv, test set di MELD: 7 emozioni + sentiment a 3 classi.
               curl -L -o test_sent_emo.csv https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv
  emotion      test.txt dell'"Emotions dataset for NLP", righe "frase;emozione":
               6 emozioni, niente "neutral" e niente sentiment.
  dailydialog  dailydialog/dialogues_test.txt e dialogues_emotion_test.txt, test set
               di DailyDialog: un dialogo per riga, turni separati da "__eou__",
               un codice di emozione per turno. Stesse 7 emozioni di MELD.
               https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/test.zip
  headlines    otagoEmotion.csv: 5.353 titoli di giornale annotati a mano (Rozado et al.,
               PLOS ONE 2022), righe "titolo,emozione". Stesse 7 emozioni di MELD.
               Sta in analysisScripts.rar su https://doi.org/10.5281/zenodo.5144113

Uso (nel venv: source venv/bin/activate):
    python valuta_bert.py --dataset meld              # tutto il test set di MELD (~2600 frasi)
    python valuta_bert.py --dataset emotion --n 300   # prova veloce su 300 frasi
    python valuta_bert.py --dataset emotion --file val.txt   # un altro file nello stesso formato
    python valuta_bert.py --dataset dailydialog --modello boltuix/bert-emotion
    python valuta_bert.py --dataset headlines

Misura:
  - emozioni: accuratezza, UAR, F1 pesata, richiamo per classe, matrice di confusione
  - sentiment, ricavato dalle stesse probabilita' (meld: confrontato con quello
    annotato; dailydialog ed emotion: quello vero e' ricavato dall'emozione,
    escludendo surprise perche' ambigua)
  - tempo per frase (il vincolo e' il "quasi real time")
Salva le predizioni in risultati_<nome modello>_<dataset>.csv.
"""
import argparse
import csv
import os
import re
import statistics
import time
from collections import Counter, defaultdict
from transformers import pipeline


# --- Lettori: ognuno restituisce (frase, emozione vera, sentiment annotato o "") ---

def leggi_meld(percorso):
    with open(percorso, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            # "\x92" e' l'apostrofo "curvo" di Windows che compare in MELD
            yield r["Utterance"].replace("\x92", "'").strip(), r["Emotion"], r["Sentiment"]

def leggi_emotion(percorso):
    with open(percorso, encoding="utf-8", errors="replace") as fh:
        for riga in fh:
            if ";" in riga:
                # divide sull'ultimo ";" nel caso la frase ne contenga uno
                frase, emozione = riga.strip().rsplit(";", 1)
                yield frase.strip(), emozione.strip().lower(), ""

def leggi_headlines(percorso):
    with open(percorso, newline="", encoding="utf-8", errors="replace") as fh:
        for titolo, emozione in csv.reader(fh):
            if re.search("[A-Za-z]", titolo):  # salta le righe senza testo (ce n'e' una)
                yield titolo.strip(), emozione, ""

CODICI_DAILYDIALOG = {"0": "neutral", "1": "anger", "2": "disgust", "3": "fear",
                      "4": "joy", "5": "sadness", "6": "surprise"}

def ripulisci(frase):
    """Il testo di DailyDialog e' tokenizzato ("I ’ ll go , ok ?"): lo ricompone."""
    frase = frase.replace("’", "'").replace("‘", "'")
    frase = re.sub(r"\s+'\s*", "'", frase)                 # "I ' ll" -> "I'll"
    frase = re.sub(r"\s+([,.!?;:%)])", r"\1", frase)       # "ok ?" -> "ok?"
    frase = re.sub(r"([($])\s+", r"\1", frase)             # "( ciao" -> "(ciao"
    return re.sub(r"\s+", " ", frase).strip()

def leggi_dailydialog(percorso):
    cartella, nome = os.path.split(percorso)
    percorso_emo = os.path.join(cartella, nome.replace("dialogues_", "dialogues_emotion_", 1))
    with open(percorso, encoding="utf-8", errors="replace") as fd, open(percorso_emo, encoding="utf-8") as fe:
        for n, (dialogo, codici) in enumerate(zip(fd, fe), 1):
            turni = [t for t in dialogo.split("__eou__") if t.strip()]
            codici = codici.split()
            if len(turni) != len(codici):
                print(f"  dialogo {n} saltato: {len(turni)} turni ma {len(codici)} emozioni")
                continue
            for turno, codice in zip(turni, codici):
                yield ripulisci(turno), CODICI_DAILYDIALOG.get(codice), ""


# --- Configurazione dei dataset ---

# Etichette dei due modelli -> 7 emozioni di MELD e DailyDialog.
# Le probabilita' delle etichette che finiscono nella stessa emozione si sommano.
MAPPA_7 = {
    "joy": "joy", "happiness": "joy", "love": "joy", "desire": "joy",
    "sadness": "sadness", "shame": "sadness", "guilt": "sadness",
    "anger": "anger", "fear": "fear", "disgust": "disgust",
    "surprise": "surprise", "confusion": "surprise",
    "neutral": "neutral", "sarcasm": "neutral",
}
SENTIMENT_7 = {"joy": "positive", "anger": "negative", "disgust": "negative",
               "fear": "negative", "sadness": "negative", "neutral": "neutral"}
EMOZIONI_7 = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

DATASET = {
    "meld": dict(file="test_sent_emo.csv", leggi=leggi_meld,
                 emozioni=EMOZIONI_7, mappa=MAPPA_7, sentiment=SENTIMENT_7,
                 titolo_sentiment="SENTIMENT (3 classi)"),
    "dailydialog": dict(file="dailydialog/dialogues_test.txt", leggi=leggi_dailydialog,
                        emozioni=EMOZIONI_7, mappa=MAPPA_7, sentiment=SENTIMENT_7,
                        titolo_sentiment="SENTIMENT (3 classi, ricavato dall'emozione, senza surprise)"),
    "headlines": dict(file="otagoEmotion.csv", leggi=leggi_headlines,
                      emozioni=EMOZIONI_7, mappa=MAPPA_7, sentiment=SENTIMENT_7,
                      titolo_sentiment="SENTIMENT (3 classi, ricavato dall'emozione, senza surprise)"),
    "emotion": dict(file="test.txt", leggi=leggi_emotion,
                    emozioni=["anger", "fear", "joy", "love", "sadness", "surprise"],
                    # love e desire restano love, disgust diventa anger; neutral e
                    # sarcasm non hanno corrispettivo e vengono ignorati (None)
                    mappa={**MAPPA_7, "love": "love", "desire": "love", "disgust": "anger",
                           "neutral": None, "sarcasm": None},
                    sentiment={"joy": "positive", "love": "positive",
                               "anger": "negative", "fear": "negative", "sadness": "negative"},
                    titolo_sentiment="POLARITA' (2 classi, senza surprise)"),
}


def predici(clf, frase, cfg):
    """
    Restituisce (emozione, sentiment) per una frase: somma le probabilita' delle
    etichette del modello per emozione del dataset e sceglie la piu' alta, poi fa
    lo stesso sommando le emozioni per sentiment (surprise esclusa).
    """
    emo, sent = defaultdict(float), defaultdict(float)
    for r in clf([frase])[0]:  # una lista di frasi -> una lista di risultati per frase
        e = cfg["mappa"].get(r["label"].lower())
        if e:
            emo[e] += r["score"]
    for e, p in emo.items():
        if e in cfg["sentiment"]:
            sent[cfg["sentiment"][e]] += p
    return max(emo, key=emo.get), max(sent, key=sent.get)

def report(titolo, classi, veri, pred):
    """Stampa accuratezza, UAR, F1 pesata, richiamo per classe e matrice di confusione."""
    n = len(veri)
    coppie = Counter(zip(veri, pred))          # (vero, predetto) -> quante volte
    n_veri, n_pred = Counter(veri), Counter(pred)
    richiamo, f1 = {}, {}
    for c in classi:
        r = coppie[c, c] / n_veri[c] if n_veri[c] else 0.0
        p = coppie[c, c] / n_pred[c] if n_pred[c] else 0.0
        richiamo[c], f1[c] = r, (2 * p * r / (p + r) if p + r else 0.0)
    acc = sum(coppie[c, c] for c in classi) / n
    uar = statistics.mean(richiamo[c] for c in classi if n_veri[c])  # media dei richiami
    f1w = sum(f1[c] * n_veri[c] for c in classi) / n                 # F1 pesata per classe
    magg, n_magg = n_veri.most_common(1)[0]

    print(f"\n=== {titolo} ({n} frasi) ===")
    print(f"Accuratezza: {acc:.1%}   UAR: {uar:.1%}   F1 pesata: {f1w:.1%}")
    print(f"(classe piu' frequente '{magg}' = {n_magg / n:.1%}: e' l'accuratezza di chi risponde sempre quella)")
    print("Richiamo per classe:")
    for c in classi:
        print(f"  {c:9s} {richiamo[c]:6.1%}  (su {n_veri[c]})")
    print("Volte che il modello dice ciascuna classe:", dict(n_pred))
    print("Matrice di confusione (righe = vero, colonne = predetto):")
    print("          " + " ".join(f"{c[:5]:>6s}" for c in classi))
    for v in classi:
        print(f"{v:9s} " + " ".join(f"{coppie[v, p]:6d}" for p in classi))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASET, default="meld", help="quale dataset valutare (default: meld)")
    ap.add_argument("--file", help="file del dataset (default: quello indicato in DATASET)")
    ap.add_argument("--n", type=int, default=0, help="usa solo le prime N frasi (0 = tutte)")
    ap.add_argument("--modello", default="j-hartmann/emotion-english-distilroberta-base",
                    help="nome del modello su Hugging Face")
    ap.add_argument("--out", help="file delle predizioni (default: risultati_<modello>_<dataset>.csv)")
    a = ap.parse_args()
    cfg = DATASET[a.dataset]
    percorso = a.file or cfg["file"]
    uscita = a.out or f"risultati_{a.modello.rstrip('/').split('/')[-1]}_{a.dataset}.csv"

    # Tiene solo le emozioni del dataset; dove il sentiment non e' annotato lo
    # ricava dall'emozione ("" per surprise, che resta fuori dal sentiment)
    righe = [(f, e, s or cfg["sentiment"].get(e, ""))
             for f, e, s in cfg["leggi"](percorso) if e in cfg["emozioni"]]
    if a.n:
        righe = righe[:a.n]
    print(f"Dataset {a.dataset}: {len(righe)} frasi da {percorso}")
    print("Distribuzione delle emozioni:", dict(Counter(e for _, e, _ in righe)))

    print("Carico il modello", a.modello, "...")
    t0 = time.perf_counter()
    clf = pipeline("text-classification", model=a.modello, top_k=None)  # tutte le etichette
    print(f"Modello caricato in {time.perf_counter() - t0:.1f} s")
    print("Esempio di uscita grezza:", [(r["label"], round(r["score"], 3)) for r in clf(["I love you"])[0][:3]])

    veri_e, pred_e, veri_s, pred_s, tempi, salvate = [], [], [], [], [], []
    for i, (frase, emozione, sent_vero) in enumerate(righe, 1):
        t = time.perf_counter()
        e, s = predici(clf, frase, cfg)
        tempi.append((time.perf_counter() - t) * 1000)
        veri_e.append(emozione)
        pred_e.append(e)
        if sent_vero:
            veri_s.append(sent_vero)
            pred_s.append(s)
        salvate.append([frase, emozione, e, sent_vero, s])
        if i % 300 == 0:
            print(f"  {i}/{len(righe)}")

    report(f"EMOZIONI ({len(cfg['emozioni'])} classi)", cfg["emozioni"], veri_e, pred_e)
    if veri_s:
        report(cfg["titolo_sentiment"], sorted(set(cfg["sentiment"].values())), veri_s, pred_s)

    tempi.sort()
    print("\n=== VELOCITA' ===")
    print(f"Tempo per frase: media {statistics.mean(tempi):.1f} ms, mediana {statistics.median(tempi):.1f} ms, "
          f"95% delle frasi sotto {tempi[max(int(len(tempi) * 0.95) - 1, 0)]:.1f} ms")

    with open(uscita, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frase", "emozione_vera", "emozione_predetta", "sentiment_vero", "sentiment_predetto"])
        w.writerows(salvate)
    print("Predizioni salvate in", uscita)

if __name__ == "__main__":
    main()
