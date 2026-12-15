@echo off
rem Scores the next 7 days and saves outputs\forecast_<date>.csv. Schedule it daily with Task Scheduler if you like.
cd /d "%~dp0"
call ".venv\Scripts\activate.bat" && stormcrew forecast
