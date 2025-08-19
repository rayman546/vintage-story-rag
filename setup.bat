@echo off
REM Vintage Story Wiki RAG System - Windows Setup Script
REM 
REM This batch script provides automated setup and installation for Windows systems.
REM It mirrors the functionality of the Makefile for cross-platform compatibility.
REM
REM Requirements: Python 3.11+
REM Optional: LM Studio for local LLM inference
REM
REM Usage:
REM   setup.bat setup     - Complete setup pipeline (install + download + ingest)
REM   setup.bat install   - Create virtual environment and install dependencies
REM   setup.bat download  - Download and process Vintage Story wiki data
REM   setup.bat ingest    - Create vector embeddings and store in ChromaDB
REM   setup.bat serve     - Start the web interface on localhost:8080
REM   setup.bat test      - Run test queries to verify system functionality
REM   setup.bat clean     - Remove generated files and reset environment
REM   setup.bat health    - Check system health and service status
REM   setup.bat help      - Show this help message

setlocal enabledelayedexpansion

REM Configuration variables
set PYTHON=python
set VENV_DIR=venv
set WIKI_DATA_DIR=wiki_data
set VECTOR_STORE_DIR=chroma_vs_wiki
set WEB_PORT=8080
set LM_STUDIO_URL=http://localhost:1234/v1
set LM_STUDIO_MODEL=qwen/qwen3-4b-2507

REM Virtual environment paths for Windows
set VENV_PYTHON=%VENV_DIR%\Scripts\python.exe
set VENV_PIP=%VENV_DIR%\Scripts\pip.exe

REM Colors for output (Windows compatible)
set GREEN=[92m
set YELLOW=[93m
set RED=[91m
set BLUE=[94m
set NC=[0m

REM Get the command argument
set COMMAND=%1
if "%COMMAND%"=="" set COMMAND=help

REM Main command dispatcher
if "%COMMAND%"=="help" goto :help
if "%COMMAND%"=="setup" goto :setup
if "%COMMAND%"=="install" goto :install
if "%COMMAND%"=="download" goto :download
if "%COMMAND%"=="ingest" goto :ingest
if "%COMMAND%"=="serve" goto :serve
if "%COMMAND%"=="test" goto :test
if "%COMMAND%"=="clean" goto :clean
if "%COMMAND%"=="health" goto :health
if "%COMMAND%"=="verify" goto :verify
if "%COMMAND%"=="status" goto :status
if "%COMMAND%"=="info" goto :info

echo %RED%Error: Unknown command '%COMMAND%'%NC%
echo Run 'setup.bat help' for available commands.
exit /b 1

:help
echo %BLUE%Vintage Story Wiki RAG System - Windows Setup Script%NC%
echo.
echo %GREEN%Available commands:%NC%
echo   %YELLOW%setup%NC%      Complete setup pipeline (install + download + ingest)
echo   %YELLOW%install%NC%    Create virtual environment and install dependencies
echo   %YELLOW%download%NC%   Download and process Vintage Story wiki data
echo   %YELLOW%ingest%NC%     Create vector embeddings and store in ChromaDB
echo   %YELLOW%serve%NC%      Start the web interface on localhost:%WEB_PORT%
echo   %YELLOW%test%NC%       Run test queries to verify system functionality
echo   %YELLOW%clean%NC%      Remove generated files and reset environment
echo   %YELLOW%health%NC%     Check system health and service status
echo   %YELLOW%verify%NC%     Verify system setup and dependencies
echo   %YELLOW%status%NC%     Show current system status
echo   %YELLOW%info%NC%       Show detailed system information
echo   %YELLOW%help%NC%       Show this help message
echo.
echo %GREEN%Quick start:%NC%
echo   setup.bat setup    # Complete setup (install + download + ingest)
echo   setup.bat serve    # Start web interface
echo.
echo %GREEN%Configuration:%NC%
echo   PYTHON=%PYTHON%
echo   VENV_DIR=%VENV_DIR%
echo   WEB_PORT=%WEB_PORT%
echo   LM_STUDIO_URL=%LM_STUDIO_URL%
goto :eof

:setup
echo %BLUE%🚀 Starting complete setup pipeline...%NC%
echo.
call :install
if errorlevel 1 exit /b 1
call :download
if errorlevel 1 exit /b 1
call :ingest
if errorlevel 1 exit /b 1
echo.
echo %GREEN%✅ Complete setup finished successfully!%NC%
echo.
echo %BLUE%Next steps:%NC%
echo   1. Start LM Studio and load the %LM_STUDIO_MODEL% model
echo   2. Run 'setup.bat serve' to start the web interface
echo   3. Open http://localhost:%WEB_PORT% in your browser
echo.
echo %BLUE%Or use the CLI:%NC%
echo   %VENV_PYTHON% cli.py "How do I make steel?"
goto :eof

:install
echo %BLUE%📦 Setting up Python environment...%NC%
echo.

REM Check if Python is available
%PYTHON% --version >nul 2>&1
if errorlevel 1 (
    echo %RED%❌ Python not found. Please install Python 3.11+ and add it to PATH.%NC%
    exit /b 1
)

REM Create virtual environment if it doesn't exist
if not exist "%VENV_DIR%\pyvenv.cfg" (
    echo %BLUE%🐍 Creating Python virtual environment...%NC%
    %PYTHON% -m venv %VENV_DIR%
    if errorlevel 1 (
        echo %RED%❌ Failed to create virtual environment%NC%
        exit /b 1
    )
    echo %GREEN%✅ Virtual environment created at %VENV_DIR%%NC%
)

REM Upgrade pip and install dependencies
echo %BLUE%📦 Installing Python dependencies...%NC%
%VENV_PIP% install --upgrade pip
if errorlevel 1 (
    echo %RED%❌ Failed to upgrade pip%NC%
    exit /b 1
)

%VENV_PIP% install -r requirements.txt
if errorlevel 1 (
    echo %RED%❌ Failed to install dependencies%NC%
    exit /b 1
)

echo %GREEN%✅ Dependencies installed successfully%NC%
goto :eof

:download
echo %BLUE%📥 Downloading and processing Vintage Story wiki...%NC%
echo %YELLOW%This may take several minutes depending on your internet connection%NC%
echo.

REM Check if virtual environment exists
if not exist "%VENV_PYTHON%" (
    echo %RED%❌ Virtual environment not found. Run 'setup.bat install' first.%NC%
    exit /b 1
)

REM Check if wiki data already exists
if exist "%WIKI_DATA_DIR%\vs_wiki_articles.jsonl" (
    echo %YELLOW%⚠️ Wiki data already exists. Skipping download.%NC%
    echo Use 'setup.bat clean' first if you want to re-download.
    goto :eof
)

%VENV_PYTHON% download_wiki.py --data-dir %WIKI_DATA_DIR%
if errorlevel 1 (
    echo %RED%❌ Failed to download wiki data%NC%
    exit /b 1
)

echo %GREEN%✅ Wiki data downloaded and processed%NC%
goto :eof

:ingest
echo %BLUE%🧠 Creating vector embeddings...%NC%
echo %YELLOW%This may take several minutes for embedding generation%NC%
echo.

REM Check if virtual environment exists
if not exist "%VENV_PYTHON%" (
    echo %RED%❌ Virtual environment not found. Run 'setup.bat install' first.%NC%
    exit /b 1
)

REM Check if wiki data exists
if not exist "%WIKI_DATA_DIR%\vs_wiki_articles.jsonl" (
    echo %RED%❌ Wiki data not found. Run 'setup.bat download' first.%NC%
    exit /b 1
)

REM Check if vector store already exists
if exist "%VECTOR_STORE_DIR%\.ingested" (
    echo %YELLOW%⚠️ Vector store already exists. Skipping ingestion.%NC%
    echo Use 'setup.bat clean' first if you want to re-create it.
    goto :eof
)

%VENV_PYTHON% ingest.py --wiki-data-dir %WIKI_DATA_DIR% --vector-store-dir %VECTOR_STORE_DIR%
if errorlevel 1 (
    echo %RED%❌ Failed to create vector embeddings%NC%
    exit /b 1
)

REM Create marker file to indicate successful ingestion
echo. > "%VECTOR_STORE_DIR%\.ingested"

echo %GREEN%✅ Vector embeddings created and stored%NC%
goto :eof

:serve
echo %BLUE%🚀 Starting web interface on http://localhost:%WEB_PORT%%NC%
echo %YELLOW%Press Ctrl+C to stop the server%NC%
echo.

REM Verify system before serving
call :verify
if errorlevel 1 exit /b 1

%VENV_PYTHON% app.py
goto :eof

:test
echo %BLUE%🧪 Running system tests...%NC%
echo.

REM Verify system before testing
call :verify
if errorlevel 1 exit /b 1

echo %YELLOW%Test 1: Basic retrieval query%NC%
%VENV_PYTHON% cli.py "How do I make steel?" --verbose
echo.

echo %YELLOW%Test 2: Animal domestication query%NC%
%VENV_PYTHON% cli.py "What animals can I domesticate?" --verbose
echo.

echo %YELLOW%Test 3: Mining query%NC%
%VENV_PYTHON% cli.py "Where do I find copper ore?" --verbose
echo.

echo %GREEN%✅ Test queries completed%NC%
goto :eof

:health
echo %BLUE%🔍 Running comprehensive health check...%NC%
echo.

REM Check if virtual environment exists
if not exist "%VENV_PYTHON%" (
    echo %RED%❌ Virtual environment not found. Run 'setup.bat install' first.%NC%
    exit /b 1
)

%VENV_PYTHON% -c "from error_handling import run_health_check; import json; result = run_health_check('%VECTOR_STORE_DIR%', '%LM_STUDIO_URL%', '%LM_STUDIO_MODEL%'); print('Overall Status:', result['overall_status']); [print(f'{k}: {v}') for k, v in result['services'].items()]; result.get('recommendations') and [print(f'💡 {rec}') for rec in result['recommendations']]"

echo.
echo %BLUE%📊 Collection Statistics:%NC%
if exist "%VECTOR_STORE_DIR%" (
    %VENV_PYTHON% ingest.py --info-only --vector-store-dir %VECTOR_STORE_DIR%
) else (
    echo %YELLOW%⚠️ Vector store not found. Run 'setup.bat ingest' first.%NC%
)
goto :eof

:verify
echo %BLUE%🔍 Verifying system setup...%NC%
echo.

REM Check Python virtual environment
if not exist "%VENV_PYTHON%" (
    echo %RED%❌ Python virtual environment not found%NC%
    echo Run 'setup.bat install' to create it.
    exit /b 1
)

%VENV_PYTHON% --version >nul 2>&1
if errorlevel 1 (
    echo %RED%❌ Python virtual environment is corrupted%NC%
    exit /b 1
)
echo %GREEN%✅ Python virtual environment OK%NC%

REM Check required files
echo.
echo %BLUE%Required files:%NC%
if not exist "requirements.txt" (
    echo %RED%❌ requirements.txt not found%NC%
    exit /b 1
)
echo ✅ requirements.txt found

if not exist "download_wiki.py" (
    echo %RED%❌ download_wiki.py not found%NC%
    exit /b 1
)
echo ✅ download_wiki.py found

if not exist "ingest.py" (
    echo %RED%❌ ingest.py not found%NC%
    exit /b 1
)
echo ✅ ingest.py found

if not exist "query_engine.py" (
    echo %RED%❌ query_engine.py not found%NC%
    exit /b 1
)
echo ✅ query_engine.py found

if not exist "app.py" (
    echo %RED%❌ app.py not found%NC%
    exit /b 1
)
echo ✅ app.py found

if not exist "cli.py" (
    echo %RED%❌ cli.py not found%NC%
    exit /b 1
)
echo ✅ cli.py found

REM Check data directories
echo.
echo %BLUE%Data directories:%NC%
if not exist "%WIKI_DATA_DIR%" (
    echo %YELLOW%⚠️ Wiki data not found. Run 'setup.bat download' to fetch it.%NC%
) else (
    echo ✅ Wiki data directory exists
)

if not exist "%VECTOR_STORE_DIR%" (
    echo %YELLOW%⚠️ Vector store not found. Run 'setup.bat ingest' to create it.%NC%
) else (
    echo ✅ Vector store directory exists
)

echo.
echo %GREEN%✅ System verification completed%NC%
goto :eof

:status
echo %BLUE%📊 Vintage Story RAG System Status%NC%
echo.

echo %BLUE%Environment:%NC%
if exist "%VENV_DIR%\pyvenv.cfg" (
    echo   Virtual environment: %GREEN%✅ Active%NC%
) else (
    echo   Virtual environment: %RED%❌ Not found%NC%
)

if exist "%VENV_PYTHON%" (
    for /f "tokens=*" %%i in ('%VENV_PYTHON% --version 2^>nul') do set PYTHON_VERSION=%%i
    echo   Python version: !PYTHON_VERSION!
) else (
    echo   Python version: Not available
)

echo.
echo %BLUE%Data Status:%NC%
if exist "%WIKI_DATA_DIR%\vs_wiki_articles.jsonl" (
    echo   Wiki data: %GREEN%✅ Available%NC%
) else (
    echo   Wiki data: %YELLOW%⚠️ Not downloaded%NC%
)

if exist "%VECTOR_STORE_DIR%\.ingested" (
    echo   Vector store: %GREEN%✅ Ready%NC%
) else (
    echo   Vector store: %YELLOW%⚠️ Not created%NC%
)

echo.
echo %BLUE%Services:%NC%
echo   Web interface: http://localhost:%WEB_PORT%
echo   LM Studio: %LM_STUDIO_URL%
echo   Model: %LM_STUDIO_MODEL%

echo.
if exist "%WIKI_DATA_DIR%\vs_wiki_articles.jsonl" (
    echo %BLUE%Statistics:%NC%
    for /f %%i in ('type "%WIKI_DATA_DIR%\vs_wiki_articles.jsonl" ^| find /c /v ""') do echo   Wiki articles: %%i
)

if exist "%VECTOR_STORE_DIR%" (
    for /f "tokens=3" %%i in ('dir "%VECTOR_STORE_DIR%" /-c ^| find "bytes"') do echo   Vector store size: %%i bytes
)
goto :eof

:info
echo %BLUE%ℹ️ System Information%NC%
echo.
echo %BLUE%Project:%NC% Vintage Story Wiki RAG System
echo %BLUE%Version:%NC% 1.0.0

if exist "%VENV_PYTHON%" (
    for /f "tokens=*" %%i in ('%VENV_PYTHON% --version 2^>nul') do echo %BLUE%Python:%NC% %%i
) else (
    echo %BLUE%Python:%NC% Not available
)

for /f "tokens=*" %%i in ('ver') do echo %BLUE%Platform:%NC% %%i

echo.
echo %BLUE%Directories:%NC%
echo   Virtual environment: %VENV_DIR%
echo   Wiki data: %WIKI_DATA_DIR%
echo   Vector store: %VECTOR_STORE_DIR%

echo.
echo %BLUE%Configuration:%NC%
echo   Web port: %WEB_PORT%
echo   LM Studio URL: %LM_STUDIO_URL%
echo   LM Studio model: %LM_STUDIO_MODEL%

echo.
echo %BLUE%Key files:%NC%
dir *.py /b 2>nul
goto :eof

:clean
echo %BLUE%🧹 Cleaning up generated files...%NC%
echo.
echo %YELLOW%This will remove:%NC%
echo   - Virtual environment (%VENV_DIR%)
echo   - Wiki data (%WIKI_DATA_DIR%)
echo   - Vector store (%VECTOR_STORE_DIR%)
echo   - Python cache files
echo.

set /p CONFIRM="Are you sure? [y/N] "
if /i not "%CONFIRM%"=="y" (
    echo %YELLOW%Cleanup cancelled%NC%
    goto :eof
)

echo %BLUE%Removing files...%NC%

if exist "%VENV_DIR%" (
    rmdir /s /q "%VENV_DIR%" 2>nul
    echo Removed virtual environment
)

if exist "%WIKI_DATA_DIR%" (
    rmdir /s /q "%WIKI_DATA_DIR%" 2>nul
    echo Removed wiki data
)

if exist "%VECTOR_STORE_DIR%" (
    rmdir /s /q "%VECTOR_STORE_DIR%" 2>nul
    echo Removed vector store
)

if exist "__pycache__" (
    rmdir /s /q "__pycache__" 2>nul
    echo Removed Python cache
)

del *.pyc 2>nul
del /s *.pyc 2>nul

echo %GREEN%✅ Cleanup completed%NC%
goto :eof

:eof