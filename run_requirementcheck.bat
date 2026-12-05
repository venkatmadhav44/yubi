@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Yubi Challenge Problem 2 - Phase 1 Requirement Checker
echo ============================================================
echo.

set FAILED=0

echo [1/5] Checking Python ^>= 3.11...
python -c "import sys; print('      Python', sys.version.split()[0]); sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo       [FAIL] Python 3.11+ is required.
    set FAILED=1
) else (
    echo       [PASS] Python version OK.
)
echo.

echo [2/5] Checking required repository files...
python -c "import pathlib, sys; req=['README.md','SUBMISSION.md','Dockerfile','Makefile','pyproject.toml','data/generate_sample.py','src/__init__.py','src/schemas.py','tests/__init__.py','tests/test_phase1_data.py']; missing=[f for f in req if not pathlib.Path(f).is_file()]; print('      Missing:', missing) if missing else print('      [PASS] All 10 required files present.'); sys.exit(1 if missing else 0)"
if errorlevel 1 set FAILED=1
echo.

echo [3/5] Checking pinned dependency versions...
python -c "import importlib.metadata as m, sys; pins={'numpy':'2.2.6','pandas':'2.3.3','scipy':'1.16.3','scikit-learn':'1.8.0','pydantic':'2.9.2','typer':'0.20.0','pytest':'8.3.3','hypothesis':'6.170.28'}; bad=[f'{k}=={v} (got {m.version(k)})' for k,v in pins.items() if m.version(k)!=v]; print('      [FAIL] Version mismatch:', bad) if bad else print('      [PASS] All 8 pinned dependencies match.'); sys.exit(1 if bad else 0)"
if errorlevel 1 set FAILED=1
echo.

echo [4/5] Checking SUBMISSION.md 8 required section headers...
python -c "import pathlib, sys; txt=pathlib.Path('SUBMISSION.md').read_text(encoding='utf-8'); hdrs=['1. Problem Definition','2. Solution Approach','3. User Interface Design','4. System Architecture','5. Invariants','6. Empirical Benchmarks','7. Trade-Off Analysis','8. AI Assistance Audit Log']; miss=[h for h in hdrs if h not in txt]; print('      [FAIL] Missing headers:', miss) if miss else print('      [PASS] All 8 SUBMISSION.md headers present.'); sys.exit(1 if miss else 0)"
if errorlevel 1 set FAILED=1
echo.

echo [5/5] Running pytest invariant and schema verification suite...
python -m pytest -q
if errorlevel 1 (
    echo       [FAIL] Pytest suite failed.
    set FAILED=1
) else (
    echo       [PASS] Pytest suite passed.
)
echo.

echo ============================================================
if "%FAILED%"=="0" (
    echo   RESULT: ALL PHASE 1 REQUIREMENTS FULFILLED [PASS]
) else (
    echo   RESULT: SOME REQUIREMENTS FAILED [FAIL]
)
echo ============================================================
pause
exit /b %FAILED%
