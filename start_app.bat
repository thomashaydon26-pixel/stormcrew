@echo off
rem Storm crew planner: first run sets everything up (about 10 minutes), later runs open in seconds.
cd /d "%~dp0"
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% --version >nul 2>&1 || (echo Python 3.10 or newer is needed: https://www.python.org/downloads/ & pause & exit /b 1)
if not exist ".venv\Scripts\activate.bat" (
  echo Creating a private Python environment...
  %PY% -m venv .venv || (pause & exit /b 1)
)
call ".venv\Scripts\activate.bat"
pip install -q -e ".[app]" || (echo Package install failed. & pause & exit /b 1)
if not exist "outputs\risk_model.joblib" (
  echo First run: downloading 30 years of weather and the OEB outage data, then training the model...
  stormcrew all || (echo Setup stopped. If the weather service says its hourly limit was reached, wait an hour and run this again. & pause & exit /b 1)
)
echo Opening the app in your browser. Close this window to stop it.
streamlit run app.py
