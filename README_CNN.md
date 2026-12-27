# CNN part

- `CNN_models.ipynb`: data, models, training and test of the CNNs (tiny, small, medium and ResNet18)
- `Gradio_cnn.py`: webcam demo with the CNNs, based on `Gradio_webcam.py`. It uses `processing_common.py` and `models_cnn.py`

Dataset: ASL-HG, `ASL_Processed_Images` (24 static letters, no J and Z). It is not in this repository: change `DATA_DIR` in the notebook.
Split by person: 1-6 training, 7-8 validation, 9-10 test.

| Model | Parameters | Test accuracy |
| --- | --- | --- |
| tiny | 26,328 | 69.9% |
| small | 101,016 | 73.0% |
| medium | 395,544 | 84.3% |
| ResNet18 | 11,188,824 | 86.4% |

The trained models (`.pt`) are not in this repository because they are too big. The demo needs them in the same folders used by the notebook.False` in `03_train_cnn.py`) sulla taglia small: mostra quanto aiuta su persone nuove.
3. (se c'è tempo) 64 px contro 96 px: cambiare `IMG_SIZE = 96` in `processing_common.py`.
