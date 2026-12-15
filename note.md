# Indicazioni dei docenti

Indicazioni ricevute dai docenti per email (4 e 9 dicembre 2026). Gli allegati sono nella repo: la lista delle aree di train in `splits/train_tiles_crop60.txt` e lo script delle metriche in `src/evaluation/official_metrics.py`, entrambi senza modifiche. I controlli che abbiamo fatto noi sui dati scaricati sono in [docs/analisi-dataset.md](docs/analisi-dataset.md), sezione "Controlli sui dati scaricati".

## Dati

- **Train filtrato.** Il training set fornito contiene tutte le finestre disponibili (104.699). Per il loro modello i docenti hanno usato **solo le finestre delle aree con almeno il 60% di terreno coltivabile**, elencate in `train_tiles_crop60.txt` (31 aree), per rendere i risultati confrontabili. Il filtro serve a dare al modello campi coltivati, non strade o acqua.
- **Il filtro vale solo per il train.** id, ood-s, ood-t e ogni altro split si usano interi, perché sul test reale non si conosce la quota di terreno coltivato.
- **Validation interna.** Il **20% delle finestre del train filtrato** è la validation interna, per l'arresto anticipato e la scelta degli iperparametri.
- **Anno 2020.** Le finestre del 2020 presenti in alcune aree di train **non sono un problema**.
- **Split id.** La cartella `val_chopped_multi_output_clear_sky` **non** è la validation interna usata nel training: è lo split **In-Distribution (id)** delle slide.
- **`scaler.json`.** È calcolato sull'intero train e **non va ricalcolato**; si usa quello di train per tutti gli split.

## Metriche

- **Script ufficiale.** Le metriche si calcolano con lo script `metrics.py` dei docenti (in `src/evaluation/official_metrics.py`), che contiene anche la formula del CRPS.
- **MASE.** Si calcola per NDVI, GNDVI ed EVI **sullo stesso split valutato**. La persistenza è l'ultimo valore valido dell'indice nella storia, ripetuto per i 3 step; la MASE è il MAE del modello diviso il MAE della persistenza su tutte le finestre e gli step validi dello split, quindi la persistenza ha MASE = 1.
- **Pinball.** È la **media sui tre quantili**, non la somma.

## Test nascosto

- Oltre agli split forniti c'è uno **split esterno** per la valutazione finale.
- Ha lo **stesso formato degli altri split**: un file `.npz` e un file `.json` per area, con le stesse chiavi, **incluse `target` e `target_mask`**.
- Come in ood-s, i nomi delle aree sono **celle di latitudine**.
