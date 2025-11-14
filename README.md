# Progetto di Classificazione Non Bilanciata per la Rilevazione di Frodi con Carte di Credito

## Introduzione

Questo progetto affronta la sfida della classificazione su dataset altamente sbilanciati, con un focus specifico sull'identificazione di frodi nelle transazioni finanziarie. La rilevazione delle frodi è un problema critico nel machine learning, poiché la classe di interesse (frodi) è estremamente rara rispetto alle transazioni legittime. I modelli tradizionali tendono a polarizzarsi verso la classe maggioritaria, ignorando o classificando erroneamente la classe minoritaria a causa della sua scarsa rappresentatività.

L'obiettivo principale è analizzare le performance iniziali di modelli di classificazione standard sul dataset "Credit Card Fraud Detection" e successivamente implementare e valutare diverse strategie per gestire lo sbilanciamento delle classi, inclusa l'assegnazione di pesi differenziati ai campioni e l'uso di funzioni di costo modificate.

## Contenuti del Progetto

Il progetto include:

- **Analisi Esplorativa dei Dati (EDA)**: Approfondimento sul dataset, la sua distribuzione e le sue caratteristiche.
- **Pre-processing dei Dati**: Tecniche applicate per normalizzare e preparare i dati per l'addestramento del modello, inclusa la gestione delle feature non trattate con PCA.
- **Suddivisione del Dataset**: Strategia di divisione in training, validation e test set per garantire una valutazione robusta.
- **Metriche di Performance**: Utilizzo di metriche appropriate per dataset sbilanciati (Precision, Recall, F1-score, Precision-Recall Curve, Class Separation Quality) e matrice di confusione.
- **Modelli Candidati**: Implementazione e valutazione di Regressione Logistica, Support Vector Machine (SVM) e Random Forest.
- **Ottimizzazione e Finetuning**: Applicazione di tecniche come la Grid Search con cross-validation per ottimizzare gli iperparametri del modello selezionato.
- **Risultati e Discussione**: Analisi delle performance finali sul test set e conclusioni.

## Requisiti

Per eseguire questo progetto, è necessario avere installato Python e le seguenti librerie:

- `pandas`
- `scikit-learn`
- `matplotlib`
- `numpy`

Puoi installare queste librerie tramite pip:

```bash
pip install pandas scikit-learn matplotlib numpy
```

## Installazione

1.  Clona il repository GitHub:
    ```bash
    git clone https://github.com/giacomodelillo/ml-2025-imbalanced-classification.git
    cd ml-2025-imbalanced-classification
    ```
2.  Assicurati di avere tutti i requisiti installati.

## Dataset

Il dataset utilizzato è "Credit Card Fraud Detection", disponibile su Kaggle. Contiene transazioni effettuate con carte di credito da titolari europei nel settembre 2013, registrate nell'arco di due giorni. Su un totale di 284.807 transazioni, solo 492 sono fraudolente (circa lo 0.172%).

**Link al Dataset**: [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Struttura del Progetto

- `main.py`: Script principale per l'esecuzione del progetto.
- `eda.py`: Script per l'analisi esplorativa dei dati.
- `ml_models.py`: Implementazione dei modelli di machine learning e delle strategie di gestione dello sbilanciamento.
- `data/`: Cartella contenente il dataset (se scaricato localmente).
- `results/`: Cartella per i grafici e i risultati generati.
- `README.md`: Questo file.

## Utilizzo

Per eseguire il progetto e replicare l'analisi:

1.  **Scarica il dataset** "Credit Card Fraud Detection" da Kaggle e posizionalo nella cartella `data/` (o modifica lo script per puntare al percorso corretto).
2.  **Esegui l'analisi esplorativa dei dati**:
    ```bash
    python eda.py
    ```
    Questo genererà i grafici iniziali di distribuzione della classe target, come mostrato nella **Figura 1**.
3.  **Esegui i modelli e le analisi**:
    ```bash
    python ml_models.py
    ```
    Questo script eseguirà l'intero workflow: pre-processing, addestramento, valutazione dei modelli (Regressione Logistica, SVM, Random Forest) con diverse configurazioni, selezione del modello ottimale e finetuning tramite Grid Search. Genererà anche tutte le curve di Precision-Recall e Class Separation Quality nelle varie fasi.

## Metodologia

Il processo di selezione e ottimizzazione del modello ha seguito le seguenti fasi:

1.  **Definizione dei Modelli Candidati**: Regressione Logistica, Support Vector Machine (con kernel RBF) e Random Forest.
2.  **Addestramento Iniziale ("Vanilla" Run)**: Ogni modello è stato addestrato con le impostazioni predefinite per stabilire una baseline.
3.  **Addestramento con Gestione dello Sbilanciamento (Run 2)**: Applicazione di tecniche come `class_weight='balanced'` per la Regressione Logistica e SVM, e `class_weight='balanced_subsample'` per Random Forest, per penalizzare gli errori sulla classe minoritaria.
4.  **Valutazione delle Performance**: Utilizzo di Precision-Recall Curve, Class Separation Quality, F1-score, Precision e Recall.
5.  **Selezione del Modello**: Scelta del modello con le migliori performance sul set di validazione. Il **Random Forest con `class_weight='balanced_subsample'`** è stato selezionato come il più promettente.
6.  **Finetuning con Grid Search**: Il modello selezionato è stato ulteriormente ottimizzato esplorando sistematicamente diverse combinazioni di iperparametri tramite `GridSearchCV` con cross-validation a 3 fold.

## Risultati

Il modello **Random Forest** ottimizzato tramite **Grid Search** ha dimostrato le migliori performance sul test set.

- **Precisione finale**: 92%
- **Recall finale**: 82%

Questi risultati indicano una chiara e buona distinzione tra le classi di frodi e non frodi, con un modello robusto e ben bilanciato capace di identificare una buona percentuale di frodi riducendo al contempo i falsi positivi.

**Esempio di Class Separation Quality (Random Forest Grid Search Finale)**:
**Esempio di Precision-Recall Curve (Random Forest Grid Search Finale)**:

## Librerie Utilizzate

- **Pandas**: Gestione e analisi dei dati strutturati.
- **Scikit-learn**: Implementazione degli algoritmi di Machine Learning e delle utilità per il pre-processing e la valutazione.
- **Matplotlib**: Creazione di visualizzazioni grafiche.
- **Numpy**: Gestione efficiente degli array multidimensionali.

## Contatti

Per domande o suggerimenti, sentiti libero di aprire una issue nel repository o contattare l'autore del progetto.

## Licenza

Questo progetto è rilasciato sotto la licenza MIT.
