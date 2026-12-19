# machine-learning-operations

```
homeworks/          # polecenia zadań: HOMEWORK1.md, HOMEWORK2.md, ...
lab1/               # rozwiązanie zadania 1 (własny venv, requirements.txt, README)
lab2/               # rozwiązanie zadania 2
lab3/               # rozwiązanie zadania 3
lab4/               # rozwiązanie zadania 4
...
data/               # zbiory danych współdzielone między labami (gitignored, pobierane automatycznie)
models/             # wytrenowane modele do ponownego użycia: models/labX/<run_name>/
```

Każdy folder `labX/` jest samodzielny: ma własne `requirements.txt`, wirtualne środowisko `.venv`
(nie jest commitowane) i `README.md` z wymaganą wersją Pythona i instrukcją uruchomienia.
Dane (`data/`) i modele (`models/`) leżą w katalogu głównym, żeby kolejne laby mogły z nich korzystać.

| Lab | Temat | Polecenie | Dane | Modele |
|---|---|---|---|---|
| [lab1](lab1/) | PyTorch Lightning, monitoring (MLflow), HPO (Optuna) | [HOMEWORK1.md](homeworks/HOMEWORK1.md) | `data/cifar-10-batches-py` | `models/lab1/` |
| [lab2](lab2/) | Serwowanie modelu jako API (BentoML, Ray Serve), benchmark dynamicznego batchowania | [HOMEWORK2.MD](homeworks/HOMEWORK2.MD) | `data/cifar-10-batches-py` | `models/lab1/best` → `models/lab2/` |
| [lab3](lab3/report.ipynb) | Wdrożenie modelu w chmurze: serverless (Azure Container Apps) | [HOMEWORK3.MD](homeworks/HOMEWORK3.MD) | – | `models/lab2/` → `models/lab3/` |
| [lab4](lab4/) | RAG kontra agent z narzędziami wyszukiwania (otwarcia szachowe) | [HOMEWORK4.MD](homeworks/HOMEWORK4.MD) | `lab4/data/` | – |
