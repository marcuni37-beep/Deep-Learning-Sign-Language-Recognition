# Parte CNN: come usare il codice

Codice in comune per le due CNN (piccola da zero e ResNet18) + la CNN piccola.
**Nota per il report:** questo codice è stato scritto con l'aiuto di un'AI (Claude): va dichiarato.

## File
| File | A cosa serve | Chi lo usa |
|---|---|---|
| `processing_common.py` | split train/validation a blocchi (`block_split`, usato anche da MediaPipe), carica le immagini, preprocessing fisso (ritaglio quadrato + resize 64x64), normalizzazione (0.5, come nelle slide), augmentation | tutte e due le CNN |
| `models_cnn.py` | la CNN piccola in 3 taglie: tiny (26k parametri), small (101k), medium (396k) | Gaia (l'amica aggiunge qui la ResNet18) |
| `03_train_cnn.py` | addestramento con validation, early stopping, curve di loss/accuracy | Gaia |
| `04_predict_cnn.py` | predizioni su foto vostre o su validation, nel formato comune | tutte e due le CNN |
| `05_evaluate.py` | valutazione UNICA per tutti i modelli (anche MLP/GNN): accuracy, coverage, macro F1, matrice di confusione | tutti |

## Ordine dei comandi
```
pip install -r requirements.txt
python 03_train_cnn.py --data "PERCORSO/asl_alphabet_train/asl_alphabet_train" --model tiny   --out runs
python 03_train_cnn.py --data "PERCORSO/asl_alphabet_train/asl_alphabet_train" --model small  --out runs
python 03_train_cnn.py --data "PERCORSO/asl_alphabet_train/asl_alphabet_train" --model medium --out runs
python 04_predict_cnn.py --checkpoint runs/small_64px/best.pt --photos "PERCORSO/nostre_foto" --out predictions/small_ourphotos.csv
python 05_evaluate.py predictions/*_ourphotos.csv --out results
```
Le foto vostre: una cartella con una sottocartella per lettera (`A/`, `B/`, ...), in JPG o PNG.

## Formato comune delle predizioni (per MLP e GNN)
CSV con colonne `path,true,pred`. Se MediaPipe non trova la mano, `pred` resta **vuoto**: `05_evaluate.py` lo conta come errore.
Le classi sono la lista fissa `processing_common.CLASSES` (27: 24 lettere senza J e Z, più del, nothing, space). Lo split è fatto da `processing_common.block_split()`; lo script MediaPipe (`01_prepare_split.py` → `splits.csv`) usa la stessa funzione, quindi i confini train/validation sono identici per tutti i modelli.

## Regole per un confronto giusto
- **Augmentation:** tutte e due le CNN usano la stessa augmentation (`train_transform` e `resnet_train_transform` in `processing_common.py`: cambiano solo dimensione e normalizzazione). Esperimento extra: small e ResNet18 con e senza augmentation (`--no_augment`).
- **Trasformazioni:** CNN piccola: `train_transform` / `val_transform` (64 px, 0.5 come nelle slide). ResNet18: `resnet_train_transform` / `resnet_val_transform` (224 px, medie ImageNet; dataset creato con `img_size=dc.RESNET_IMG_SIZE`).
- **Valutazione:** stesse foto di test, `05_evaluate.py` per tutti, parametri contati tutti con `count_parameters`, tempo misurato da `04_predict_cnn.py` (CPU, 1 thread, un'immagine alla volta, dal file alla lettera) sullo stesso computer. Per MLP/GNN il tempo deve includere MediaPipe.

## Esperimenti per il report (parte CNN piccola)
1. tiny / small / medium: grafico "numero di parametri vs accuracy sulle vostre foto".
2. Con e senza augmentation (`--no_augment`) sulla taglia small: mostra quanto aiuta su persone nuove.
3. (se c'è tempo) 64 px contro 96 px: cambiare `IMG_SIZE = 96` in `processing_common.py`.
