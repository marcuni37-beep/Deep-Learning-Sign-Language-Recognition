# Parte CNN: come usare il codice

Codice in comune per le due CNN (piccola da zero e ResNet18) + la CNN piccola.
**Nota per il report:** questo codice è stato scritto con l'aiuto di un'AI (Claude): va dichiarato.

## File
| File | A cosa serve | Chi lo usa |
|---|---|---|
| `00_check_data.py` | da lanciare UNA volta: conta le foto per lettera e salva `check_data.png` per controllare l'ipotesi "100 foto di fila = 1 persona" e che il ritaglio quadrato non tagli la mano | tutti |
| `processing_common.py` | split per PERSONA train/validation/test (`person_split`, usato anche da MediaPipe), carica le immagini, preprocessing fisso (ritaglio quadrato + resize 64x64), normalizzazione (0.5, come nelle slide), augmentation | tutte e due le CNN |
| `models_cnn.py` | la CNN piccola in 3 taglie: con 24 classi tiny 26.328 parametri, small 101.016, medium 395.544 | Gaia (l'amica aggiunge qui la ResNet18) |
| `03_train_cnn.py` | addestramento con validation, early stopping, curve di loss/accuracy | Gaia |
| `04_predict_cnn.py` | predizioni su foto vostre, su validation (persone 7-8) o su test (persone 9-10), nel formato comune | tutte e due le CNN |
| `05_evaluate.py` | valutazione UNICA per tutti i modelli (anche MLP/GNN): accuracy, coverage, macro F1, matrice di confusione | tutti |

## Ordine dei comandi
Ogni script ha in cima un blocco `# ---- SETTINGS ----`: si cambiano lì i valori (percorsi, modello, learning rate…) e poi si lancia lo script senza opzioni.
```
pip install -r requirements.txt
python 00_check_data.py     # SETTINGS: DATA_DIR = cartella ASL-HG raw. Guardare check_data.png
python 03_train_cnn.py      # SETTINGS: DATA_DIR = cartella ASL-HG raw, MODEL = "tiny" (poi "small", poi "medium")
python 04_predict_cnn.py    # SETTINGS: CHECKPOINT = runs/<modello>_64px_lr0.001/best.pt, PHOTOS_DIR = nostre foto, oppure DATA_DIR + SPLIT = "val" / "test", OUT_FILE
python 05_evaluate.py       # SETTINGS: PREDICTION_FILES = lista dei CSV di predizioni
```
Le cartelle dei risultati si chiamano `runs/<modello>_64px_lr<learning rate>` (più `_noaug` se `AUGMENT = False`), così la ricerca del learning rate non sovrascrive i run precedenti.
Le foto vostre: una cartella con una sottocartella per lettera (`A/`, `B/`, ...), in JPG o PNG.

## Formato comune delle predizioni (per MLP e GNN)
CSV con colonne `path,true,pred`. Se MediaPipe non trova la mano, `pred` resta **vuoto**: `05_evaluate.py` lo conta come errore.
Le classi sono la lista fissa `processing_common.CLASSES` (24 lettere statiche: niente J e Z, niente numeri; del/nothing/space non esistono in ASL-HG). Lo split è fatto da `processing_common.person_split()`: persone 1-6 train, 7-8 validation, 9-10 test. Lo script MediaPipe (`01_prepare_split.py` → `splits.csv`, colonna `split` = train/val/test) usa la stessa funzione, quindi train, validation e test sono identici per tutti i modelli.

## Validation e test (dataset ASL-HG)
- **Validation (persone 7-8):** usata a ogni epoca da `03_train_cnn.py` (early stopping, miglior checkpoint) e per scegliere gli iperparametri (learning rate, taglia, augmentation). Si può guardare quante volte si vuole.
- **Test (persone 9-10):** `04_predict_cnn.py` con `SPLIT = "test"`, UNA sola volta alla fine, sui modelli già scelti. Mai usarla per scegliere qualcosa.
- **Nostre foto:** secondo test, ancora più difficile (persone, luce e sfondi nuovi), anche questo solo alla fine.

## Regole per un confronto giusto
- **Augmentation:** tutte e due le CNN usano la stessa augmentation (`train_transform` e `resnet_train_transform` in `processing_common.py`: cambiano solo dimensione e normalizzazione; entrambe includono lo specchio casuale per le foto con la mano sinistra). Esperimento extra: small e ResNet18 con e senza augmentation (`AUGMENT = False` in `03_train_cnn.py`).
- **Trasformazioni:** CNN piccola: `train_transform` / `val_transform` (64 px, 0.5 come nelle slide). ResNet18: `resnet_train_transform` / `resnet_val_transform` (224 px, medie ImageNet; dataset creato con `img_size=dc.RESNET_IMG_SIZE`).
- **Valutazione:** stesse foto di test, `05_evaluate.py` per tutti, parametri contati tutti con `count_parameters`, tempo misurato da `04_predict_cnn.py` (CPU, 1 thread, un'immagine alla volta, dal file alla lettera) sullo stesso computer. Per MLP/GNN il tempo deve includere MediaPipe.

## Esperimenti per il report (parte CNN piccola)
1. tiny / small / medium: grafico "numero di parametri vs accuracy" (scelta sulla validation, risultato finale su test persone 9-10 e sulle vostre foto).
2. Con e senza augmentation (`AUGMENT = False` in `03_train_cnn.py`) sulla taglia small: mostra quanto aiuta su persone nuove.
3. (se c'è tempo) 64 px contro 96 px: cambiare `IMG_SIZE = 96` in `processing_common.py`.
