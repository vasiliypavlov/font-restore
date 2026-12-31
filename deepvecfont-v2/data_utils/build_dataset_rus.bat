@echo off
chcp 65001 >nul
cd /d "%~dp0"

set FFPYTHON="C:\Program Files\FontForgeBuilds\bin\ffpython.exe"

echo ===================================================
echo [1/4] Конвертация TTF в SFD через FontForge...
echo ===================================================
%FFPYTHON% convert_ttf_to_sfd.py --split train --language rus
if errorlevel 1 goto :error
%FFPYTHON% convert_ttf_to_sfd.py --split test --language rus
if errorlevel 1 goto :error

echo.
echo ===================================================
echo [2/4] Рендеринг растровых глифов (64x64)...
echo ===================================================
python write_glyph_imgs.py --split train --language rus
if errorlevel 1 goto :error
python write_glyph_imgs.py --split test --language rus
if errorlevel 1 goto :error

echo.
echo ===================================================
echo [3/4] Упаковка датасета и расчет mean/stddev...
echo ===================================================
python write_data_to_dirs.py --split train --language rus
if errorlevel 1 goto :error
python write_data_to_dirs.py --split test --language rus
if errorlevel 1 goto :error

echo.
echo ===================================================
echo [4/4] Расчет вспомогательных точек кривых Безье...
echo ===================================================
python relax_rep.py --split train --language rus --max_len 51 --n_chars 66
if errorlevel 1 goto :error
python relax_rep.py --split test --language rus --max_len 51 --n_chars 66
if errorlevel 1 goto :error

echo.
echo ===================================================
echo ГОТОВО! Датасет rus успешно собран.
echo ===================================================
pause
exit /b 0

:error
echo.
echo [ОШИБКА] Выполнение прервано из-за сбоя на одном из этапов!
pause
exit /b 1
