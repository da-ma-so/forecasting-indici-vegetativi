"""Training: loss, ciclo di training e comandi che allenano.

- losses.py:     pinball loss mascherata sui 9 output
- train.py:      passo, epoca, loss di validation, arresto anticipato, previsioni
- full_run.py:   comando `train`: training completo con checkpoint dell'epoca migliore
- first_run.py:  comando `prima-run`: prima run sul sottoinsieme di train
- tuning.py:     logica della ricerca casuale: piano, configurazioni, scelta del vincitore
- tuning_run.py: comando `tune`: run del tuning con ripresa e tabelle
- final_plan.py: lettura e controlli del piano finale.yaml
- final_run.py:  comando `finale`: reti, ensemble e calibrazione del modello finale
"""
