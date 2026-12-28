@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=D:\rustmedia\.venv\Scripts;%USERPROFILE%\.cargo\bin;%PATH%"
set "PYO3_PYTHON=D:\rustmedia\.venv\Scripts\python.exe"
set "CARGO_TARGET_DIR=D:\rmTarget"
cd /d D:\rustmedia
maturin build --release -m crates/media-python/Cargo.toml -o dist
