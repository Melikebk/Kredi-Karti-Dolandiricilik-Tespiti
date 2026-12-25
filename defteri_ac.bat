@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt || goto hata
python -m jupyter notebook fraud_analizi.ipynb
:hata
pause
