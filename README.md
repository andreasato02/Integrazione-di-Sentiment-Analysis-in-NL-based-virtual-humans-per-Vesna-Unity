# Integrazione di Sentiment Analysis in NL-based virtual humans per Vesna-Unity

Prototipo per rilevare l'emozione con cui un utente parla a un virtual human (VH) in un ambiente di realtà virtuale, così che il VH possa reagire con espressioni facciali e risposte coerenti. Lavoro di stage, in corso.

> **Stato (novembre 2026):** il prototipo audio + testo è completo e collegato a un agente Jason in Unity. D'accordo con la relatrice, la parte audio è ora accantonata (pochi dataset adatti) e il lavoro prosegue sull'emozione dal **testo**: valutazione di due modelli inglesi (`boltuix/bert-emotion` e `j-hartmann/emotion-english-distilroberta-base`) su MELD, DailyDialog, Emotions dataset e titoli di giornale (vedi sotto).

## Cosa fa

Dato un testo o un file audio, restituisce l'emozione dell'utente:

1. **Audio → testo:** Whisper (`openai/whisper-small`) trascrive la frase.
2. **Emozione dal testo:** `MilaNLProc/feel-it-italian-emotion` (anger, joy, sadness, fear).
3. **Emozione dalla voce:** `hughlan1214/Speech_Emotion_Recognition_wav2vec2-large-xlsr-53_240304_SER_fine-tuned2.0` (anche disgust, surprise, neutral).
4. **Fusione:** modo `equa` con peso della voce 0,8 (default). Il testo vota solo sulle 4 emozioni che conosce; su disgust, surprise e neutral decide la voce. Scelta in base alle prove con la voce reale (vedi sotto).
5. **Vocabolario del VH:** il campo `emozione_vh` traduce l'etichetta nelle stringhe accettate dal corpo Unity (`happy`, `sad`, `angry`, `fear`, `surprised`, `disgust`, `neutral`).

## Requisiti

- Python 3 e `ffmpeg` (su Mac: `brew install ffmpeg`)
- Circa 3-4 GB di spazio per i modelli, scaricati al primo avvio
- `numpy` (installato insieme a `torch`)

## Installazione

```bash
cd stage
python3 -m venv venv
source venv/bin/activate
pip install torch "transformers<5" sentencepiece flask
```

`transformers` va tenuto sotto la versione 5: con la 5 il tokenizer del modello FEEL-it dà errore.

## Uso

Ogni volta in un nuovo terminale, riattiva prima l'ambiente: `source venv/bin/activate`.

**Analizzare un file audio dal terminale**

```bash
python analizza_audio.py percorso/del/file.m4a
```

**Avviare il server** (porta 5001)

```bash
python app.py
```

Aspetta la riga `Running on http://127.0.0.1:5001`, poi da un altro terminale:

```bash
# Solo testo
curl -X POST http://127.0.0.1:5001/mood \
  -H "Content-Type: application/json" \
  -d '{"text": "Che bella notizia, sono felicissimo!"}'

# Audio
curl -X POST http://127.0.0.1:5001/mood/audio \
  -F "audio=@percorso/del/file.m4a"
```

Esempio di risposta (testo):

```json
{"emozione_vh": "happy", "mood": "joy", "score": 0.9994,
 "tutte": {"anger": 0.0001, "fear": 0.0002, "joy": 0.9994, "sadness": 0.0002}}
```

La risposta audio contiene anche `testo` (trascrizione), `da_testo` e `da_voce`.

Campi facoltativi di `/mood/audio`:

| Campo | Valori | Default | Significato |
|---|---|---|---|
| `peso_audio` | 0-1 | 0.8 | peso della voce nella fusione |
| `fusione` | `semplice`, `equa` | `equa` | modo di combinare testo e voce |

## Valutazione

`valuta.py` esegue il prototipo su un insieme di registrazioni e misura accuratezza e tempi.

1. Metti le registrazioni in una cartella `audio/` e scrivi `casi.csv`, una riga per file, con l'emozione che volevi esprimere:

   ```
   file,atteso
   audio/01.m4a,anger
   audio/02.m4a,sadness
   ```

2. Lancia:

   ```bash
   python valuta.py casi.csv          # peso della voce 0.8, come nel prototipo
   python valuta.py casi.csv 0.6      # oppure un altro peso
   ```

Salva `risultati.csv` e stampa accuratezza di testo, voce e fusione, l'effetto del peso, i casi di discordanza e i tempi medi per fase.

## Valutazione della voce su Emozionalmente

Per misurare il modello vocale su più dati si usa [Emozionalmente](https://doi.org/10.5281/zenodo.12616095), un corpus italiano di parlato emotivo recitato (6.902 clip, 431 parlanti, 7 emozioni, licenza CC BY 4.0).

1. Scarica `emozionalmente.zip` da Zenodo (circa 560 MB) ed estrailo, ad esempio in `~/Downloads/emozionalmente` (contiene `audio/` e `metadata/`).
2. Valutazione su un campione del test set (parlanti mai visti in addestramento):

   ```bash
   python valuta_emozionalmente.py ~/Downloads/emozionalmente --n 150
   ```

   `--n` è il numero di clip per emozione. Stampa accuratezza, richiamo per emozione, matrice di confusione e tempi.

Risultati sul test set (1.334 clip, solo voce):

| | Modello vocale |
|---|---|
| UAR (media dei richiami) | 46,8% |
| Accuratezza | 47,1% |
| Positivo / negativo / neutro | 68,1% |
| Clip classificate "joy" | 532 su 1.334 |

Per confronto: caso 14,3%, ascoltatori umani 66%, wav2vec2 fine-tuned sul dataset (paper) 82,45% UAR. Il modello risponde "joy" troppo spesso ed è molto sicuro di sé anche quando sbaglia (94% di confidenza media per il 55% di correttezza), quindi il suo punteggio va preso con cautela.

## Prime registrazioni personali (indicative)

8 registrazioni di una sola persona, quindi sono solo un'indicazione:

- Voce: 5/8 corrette. Testo: 2/8. Fusione (peso 0,6): 4/8.
- La voce distingue frasi uguali dette con toni diversi; il testo no.
- La rabbia è l'emozione più difficile da riconoscere dalla voce.
- Il modello di testo non ha una classe "neutro" e tende a rispondere `sadness` a frasi neutre.
- Tempo medio di elaborazione: circa 1,3 s per frase (Whisper è la fase più lenta).

## Prove dal vivo in Unity (voce reale, una persona)

Il servizio è stato collegato a un agente Jason nel ramo CateMiki di VEsNA-Unity: l'emozione rilevata arriva all'agente come evento `user_emotion(Emozione, Score)` e l'avatar la mostra sul volto. Con la fusione precedente (`semplice`, peso 0,6), su 15 frasi recitate:

| Componente | Giuste |
|---|---|
| Voce | 7/15 |
| Fusione semplice 0,6 | 5/15 |
| Testo (FEEL-it) | 4/15 |

La fusione andava peggio della voce da sola: il testo rispondeva `sadness` anche a frasi neutre ("Domani vado all'università alle 9") e trascinava il risultato. Da qui il passaggio a `equa` con peso 0,8, che sulle 8 registrazioni di `casi.csv` dà 5/8 (testo da solo 2/8). Campione piccolo: i numeri sono indicativi.

## Emozioni dal testo: confronto di modelli su quattro dataset

`bert/valuta_bert.py` valuta un modello di emozioni dal testo (inglese) su uno di quattro dataset, frase per frase e senza il contesto del dialogo. Misura emozioni e sentiment (accuratezza, UAR, F1 pesata, richiamo per classe, matrice di confusione) e il tempo per frase.

**Modelli**

- [`j-hartmann/emotion-english-distilroberta-base`](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) (default): DistilRoBERTa, 7 etichette (le stesse di MELD). Addestrato su 6 dataset, **tra cui MELD e l'Emotions dataset**.
- [`boltuix/bert-emotion`](https://huggingface.co/boltuix/bert-emotion): BERT molto piccolo (~11M parametri, 45 MB), 13 etichette. La scheda non dice su quali dati è addestrato (solo "custom" e "chatgpt"); le prime 6 etichette coincidono con quelle dell'Emotions dataset e lì fa il 94,7%, quindi **probabilmente l'Emotions dataset è tra i suoi dati**.

**Dataset**

| Dataset | Testo | Emozioni | Sentiment |
|---|---|---|---|
| `meld` | 2.610 battute di *Friends* (test set) | 7 | annotato (3 classi) |
| `dailydialog` | 7.740 turni di dialoghi quotidiani scritti (test set) | 7, come MELD (82% neutral) | ricavato dall'emozione, surprise esclusa |
| `emotion` | 2.000 frasi tipo blog/tweet (test set) | 6, con love e senza neutral | polarità ricavata dall'emozione, surprise esclusa |
| `headlines` | 5.352 titoli di giornale annotati a mano (Rozado et al., 2022) | 7, come MELD (43% neutral) | ricavato dall'emozione, surprise esclusa |

DailyDialog e i titoli di giornale sono gli unici che nessuno dei due modelli ha visto in addestramento, quindi sono i confronti più affidabili. I risultati su MELD e soprattutto sull'Emotions dataset sono ottimistici.

```bash
cd bert
# MELD
curl -L -o test_sent_emo.csv https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv
# DailyDialog (il link ufficiale http://yanran.li/files/ijcnlp_dailydialog.zip non funziona più: copia su Hugging Face)
curl -L -o dd.zip https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/test.zip
unzip -j dd.zip test/dialogues_test.txt test/dialogues_emotion_test.txt -d dailydialog
# Emotions dataset: test.txt da Kaggle ("Emotions dataset for NLP"), da mettere in bert/
# Titoli di giornale (Zenodo, CC BY 4.0): otagoEmotion.csv dentro analysisScripts.rar (5 MB)
curl -L -o analysisScripts.rar "https://zenodo.org/records/7073014/files/analysisScripts.rar?download=1"
tar -xf analysisScripts.rar otagoEmotion.csv

python valuta_bert.py --dataset dailydialog                       # modello di default (j-hartmann)
python valuta_bert.py --dataset meld --modello boltuix/bert-emotion
python valuta_bert.py --dataset emotion --n 300                   # prova veloce
```

Le etichette dei modelli sono ridotte a quelle del dataset (per boltuix: love, desire → joy su MELD/DailyDialog e → love sull'Emotions dataset; shame, guilt → sadness; confusion → surprise; sarcasm → neutral, ignorato dove neutral non esiste). Le predizioni sono salvate in `risultati_<modello>_<dataset>.csv`.

**Risultati sulle emozioni** (accuratezza / UAR)

| Dataset | Sempre la classe più frequente | boltuix | j-hartmann |
|---|---|---|---|
| **DailyDialog** (non visto) | 81,7% (neutral) | 56,1% / 40,4% | **61,1% / 52,1%** |
| MELD (visto da j-hartmann) | 48,1% (neutral) | 44,6% / 27,3% | 49,8% / 39,4% |
| **Titoli di giornale** (non visti) | 42,6% (neutral) | 36,7% / 20,6% | **39,0% / 27,1%** |
| Emotions dataset (visto da j-hartmann, probabilmente anche da boltuix) | 34,8% (joy) | 94,7% / 93,5% | 84,0% / 73,9% |

**Risultati sul sentiment** (accuratezza / UAR)

| Dataset | boltuix | j-hartmann |
|---|---|---|
| DailyDialog (3 classi) | 67,1% / 63,6% | 65,2% / 65,8% |
| MELD (3 classi) | 50,9% / 48,5% | 60,7% / 57,8% |
| Titoli di giornale (3 classi) | 49,1% / 41,8% | 56,4% / 47,0% |
| Emotions dataset (2 classi) | 99,5% / 99,5% | 95,3% / 94,9% |

Osservazioni:

- **DailyDialog:** j-hartmann riconosce molto meglio le emozioni minori (anger 32% contro 14%, disgust 49% contro 19%, surprise 80% contro 52%) e scambia meno spesso il neutro per joy (richiamo di neutral 64% contro 54%), ma riconosce meno joy (45% contro 78%). Entrambi restano sotto chi risponde sempre "neutral": il problema principale è che danno un'emozione a frasi neutre. Nel sentiment j-hartmann trova molto meglio il negativo (81% contro 46%), boltuix il positivo (79% contro 49%).
- **Titoli di giornale:** il compito è difficile anche per le persone: nel paper originale due annotatori scelgono la stessa emozione solo nel 36% dei casi. Il risultato di j-hartmann (39,0% / 27,1%) riproduce quello del paper (38,8% di accuratezza, 27,0% di accuratezza bilanciata). Entrambi restano sotto chi risponde sempre "neutral" e quasi non riconoscono surprise (j-hartmann 6%, boltuix 11%). boltuix risponde "neutral" al 65% dei titoli e riconosce disgust solo nel 4% dei casi (j-hartmann 20%). Anche qui j-hartmann trova meglio il negativo (64% contro 29%).
- **MELD:** boltuix va peggio di chi risponde sempre "neutral"; delle 345 frasi arrabbiate, 67 le classifica `joy`.
- **Emotions dataset:** il 94,7% di boltuix, vicino al 92–96% dei BERT addestrati proprio su questo dataset, fa pensare che l'abbia visto in addestramento (la scheda non lo dice). j-hartmann non ha la classe love (richiamo 0%, finisce quasi tutta in joy).
- **Velocità** (MacBook Air M2, mediana per frase): boltuix ~3 ms, j-hartmann ~7 ms. Entrambi adatti al tempo reale.

## File

| File | Descrizione |
|---|---|
| `analizza_audio.py` | Modelli, fusione, mappatura verso il vocabolario del VH |
| `app.py` | Server Flask con gli endpoint `/mood` e `/mood/audio` |
| `valuta.py` | Valutazione su `casi.csv`, produce `risultati.csv` |
| `bert/valuta_bert.py` | Valuta un modello di emozioni dal testo su MELD, DailyDialog, Emotions dataset o titoli di giornale (emozioni, sentiment, tempi) |
| `valuta_emozionalmente.py` | Valutazione del modello vocale su un campione di Emozionalmente |

## Limiti noti

- Le registrazioni personali sono poche e di una sola voce.
- Emozionalmente è parlato recitato: non si sa quanto le cifre valgano per voce spontanea in VR, con altri microfoni.
- Il modello vocale risponde "joy" troppo spesso e la sua confidenza è poco affidabile: la soglia sul punteggio dell'agente Jason (`Score >= 0.4`) viene superata quasi sempre.
- Il modello di testo (FEEL-it) è il punto debole: non ha la classe "neutro" e tende a rispondere `sadness` anche con alta confidenza.
- Il peso testo/voce (equa, 0,8) è scelto su poche registrazioni di una sola persona.
- Il codice di integrazione con Unity/Jason (messaggio `mood`, piani dell'agente, registrazione dal microfono) è nel progetto VEsNA-Unity locale, non in questo repository.
- I modelli di testo valutati e i quattro dataset sono in inglese, mentre l'utente del VH parlerà italiano.
- Sul testo, i confronti su dati mai visti dai modelli (DailyDialog e titoli di giornale) sono su testo scritto, non parlato.

## Riferimenti

- S. Poria et al., *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations*, ACL 2019.
- Y. Li et al., *DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset*, IJCNLP 2017 (CC BY-NC-SA 4.0).
- E. Saravia et al., *CARER: Contextualized Affect Representations for Emotion Recognition*, EMNLP 2018 (Emotions dataset).
- D. Rozado, R. Hughes, J. Halberstadt, *Longitudinal analysis of sentiment and emotion in news media headlines using automated labelling with Transformer language models*, PLOS ONE 17(10), 2022. Dati: DOI 10.5281/zenodo.5144113 (CC BY 4.0).
- J. Hartmann, *Emotion English DistilRoBERTa-base*, https://huggingface.co/j-hartmann/emotion-english-distilroberta-base/, 2022.
- F. Catania, J. W. Wilke, F. Garzotto, *Emozionalmente: A Crowdsourced Corpus of Simulated Emotional Speech in Italian*, IEEE Transactions on Audio, Speech and Language Processing, vol. 33, 2025. DOI 10.1109/TASLPRO.2025.3540662. Dataset: DOI 10.5281/zenodo.12616095 (CC BY 4.0).
