@echo off




::setlocal
setlocal EnableDelayedExpansion  
cd /d "%~dp0"
if errorlevel 1 exit /b 1
set "NON_INTERACTIVE="
if /i "%~2"=="--non-interactive" set "NON_INTERACTIVE=1"
REM Crucial for !PATH! to work

REM Color support
:: ANSI color codes
:: Red: 31m
:: Green: 32m
:: Yellow: 33m
:: Blue: 34m
:: Magenta: 35m
:: Cyan: 36m
:: White/Gray: 37m
:: Reset: 0m (back to the terminal's default color)
:: Define the ANSI escape character
REM !ESC![36m....!ESC![0m

for /f "tokens=1,2 delims=#" %%a in ('"prompt #$H#$E# & echo on & for %%b in (1) do rem"') do (
    set "ESC=%%b"
)
:: Enable virtual terminal support for ANSI colors (if not already enabled)
:: Required for the color codes to work
reg query "HKCU\Console" /v VirtualTerminalLevel >nul 2>&1
if %errorlevel% neq 0 (
    reg add "HKCU\Console" /v VirtualTerminalLevel /t REG_DWORD /d 1 /f >nul
    echo.
    echo Virtual terminal support has been enabled.
    echo You may need to restart the console for the change to take effect.
    echo.
    if not defined NON_INTERACTIVE pause
)


:: PYTHON VERSION IN SEVERAL FORMATS
set "PY_VER=3.12.2"
:: We also need the "short" version (3.13) for some paths/names
for /f "tokens=1,2 delims=." %%a in ("%PY_VER%") do set "PY_SHORT=%%a.%%b"
:: We need the "tag" version (313) for wheels
set "PY_TAG=%PY_VER:.=%"
set "PY_TAG=%PY_TAG:~0,2%%PY_TAG:~2,1%" 
:: If PY_VER is 3.13.0, PY_TAG becomes 313
echo  !ESC![36mCreating package with Python %PY_VER%!ESC![0m


:: This script lives in env\windows\; everything else is relative to the repository root.
for %%i in ("%~dp0..\..") do set "CURRENT_FOLDER=%%~fi\"
echo Repository root: %CURRENT_FOLDER%
pushd "%CURRENT_FOLDER%"

:: Step 0: Handle output folder parameter
set "TARGET_FOLDER=%~1"
if "%TARGET_FOLDER%"=="" (
    set "TARGET_FOLDER=stamp_python"
)
for %%i in ("%TARGET_FOLDER%") do set "TARGET_FOLDER=%%~fi"


echo !ESC![36mTarget folder is: %TARGET_FOLDER%!ESC![0m


:: Enable Long Paths (Good practice)
@echo off
reg query "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled | findstr /c:"0x1" >nul
if errorlevel 1 (
    echo [WARN] Long paths are not enabled. Enable them as administrator if installation hits path limits.
)

:: Check if cmake is installed and accessible
set "CMAKE_EXE_PATH="
::cmake --version >nul 2>&1
::if %ERRORLEVEL% EQU 0 (
::    echo CMake is already installed.
::    goto end_cmake
::)
where cmake >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    for /f "delims=" %%i in ('where cmake') do if not defined CMAKE_EXE_PATH set "CMAKE_EXE_PATH=%%i"
)
if defined CMAKE_EXE_PATH (
    echo CMake is already installed at !CMAKE_EXE_PATH!.
    "!CMAKE_EXE_PATH!" --version
    if errorlevel 1 exit /b 1
    goto end_cmake
)

:: Set URLs and file paths
set "CMAKE_VERSION=3.29.2"
set "CMAKE_URL=https://github.com/Kitware/CMake/releases/download/v%CMAKE_VERSION%/cmake-%CMAKE_VERSION%-windows-x86_64.msi"
set "CMAKE_INSTALLER=cmake-%CMAKE_VERSION%-windows-x86_64.msi"
set "CMAKE_INSTALL_DIR_DEFAULT=C:\Program Files\CMake"
set "CMAKE_BIN_PATH=%CMAKE_INSTALL_DIR_DEFAULT%\bin"

::set CMAKE_URL=https://github.com/Kitware/CMake/releases/latest/download/cmake-3.29.2-windows-x86_64.msi
::set CMAKE_INSTALLER=cmake-latest.msi
::set CMAKE_PATH=C:\Program Files\CMake\bin

echo Downloading CMake installer (%CMAKE_INSTALLER%)...
curl -L -o "%CMAKE_INSTALLER%" "%CMAKE_URL%"
if errorlevel 1 (
    echo Error: Failed to download CMake.
    exit /b 1
)
::echo Downloading CMake installer...
::curl -L -o %CMAKE_INSTALLER% https://github.com/Kitware/CMake/releases/latest/download/cmake-3.29.2-windows-x86_64.msi


echo Installing CMake silently...
msiexec /i "%CMAKE_INSTALLER%" /quiet /norestart
if errorlevel 1 (
    echo Error: CMake installation command failed. Check MSI logs if necessary.
    REM Consider deleting the installer: del "%CMAKE_INSTALLER%"
    exit /b 1
)


:: Wait a bit to make sure it's installed
echo Waiting for CMake installation to finalize...
timeout /t 15 >nul


::if exist "%CMAKE_PATH%\cmake.exe" (
::    set "PATH=!PATH!;%CMAKE_PATH%"
::    echo CMake path added to PATH temporarily.
::) else (
::    echo CMake not found at %CMAKE_PATH%
::)

if exist "%CMAKE_BIN_PATH%\cmake.exe" (
    echo CMake appears to be installed in %CMAKE_BIN_PATH%.
    set "PATH=%CMAKE_BIN_PATH%;!PATH!" REM Prepend to PATH for current session
    echo CMake path added to PATH temporarily.
) else (
    echo CMake not found at "%CMAKE_BIN_PATH%" after installation attempt.
    echo Please check CMake installation manually.
    REM Consider deleting the installer: del "%CMAKE_INSTALLER%"
    exit /b 1
)


:: Test installation
cmake --version
if %ERRORLEVEL% neq 0 (
    echo CMake installation failed or PATH not set. Please restart your terminal and check manually.
    REM Consider deleting the installer: del "%CMAKE_INSTALLER%"
    exit /b 1
)

echo CMake installed successfully.
REM Optionally delete the installer
REM del "%CMAKE_INSTALLER%"

:end_cmake

:: Detect 7-Zip installation
set "SEVENZIP_EXE=C:\Program Files\7-Zip\7z.exe"
if not exist "%SEVENZIP_EXE%" set "SEVENZIP_EXE=C:\Program Files (x86)\7-Zip\7z.exe"
if not exist "%SEVENZIP_EXE%" (
    for /f "delims=" %%i in ('where 7z.exe 2^>nul') do (
        set "SEVENZIP_EXE=%%i"
        goto :found_7z
    )
    echo Error: 7-Zip not found. Please install 7-Zip from https://www.7-zip.org and try again.
    exit /b 1
)
:found_7z
echo [INFO] Using 7-Zip at: %SEVENZIP_EXE%

:: Step 1: Unzip Python embedded package into the target folder
if exist "%TARGET_FOLDER%\python.exe" (
    "%TARGET_FOLDER%\python.exe" -c "import sys; expected=tuple(map(int, '%PY_VER%'.split('.'))); assert sys.version_info[:3] == expected, (sys.version, expected)"
    if errorlevel 1 (
        echo Error: existing target Python does not match %PY_VER%. Use a new target folder.
        exit /b 1
    )
    echo [INFO] Resuming installation with existing Python %PY_VER%.
    goto :python_extracted
)
set "PYTHON_EMBEDDED_ZIP_INSTALLER_URL=https://www.python.org/ftp/python/%PY_VER%/python-%PY_VER%-embed-amd64.zip"
echo DEBUG: PYTHON_INSTALLER_URL set to [%PYTHON_EMBEDDED_ZIP_INSTALLER_URL%]
set "PYTHON_EMBEDDED_INSTALLER_ZIP=python-%PY_VER%-embed-amd64.zip"
echo Decompressing python-%PY_VER%-embed-amd64.zip
if not exist "python-%PY_VER%-embed-amd64.zip" (
    echo Downloading Python installer (%PYTHON_EMBEDDED_INSTALLER_ZIP%)
    curl -fL --retry 3 -o "%PYTHON_EMBEDDED_INSTALLER_ZIP%" "%PYTHON_EMBEDDED_ZIP_INSTALLER_URL%"
    if errorlevel 1 (
        echo Error: Failed to download Python installer from %PYTHON_INSTALLER_URL%.
        del "%PYTHON_INSTALLER_EXE%" >nul 2>&1
        exit /b 1
    )
)
"%SEVENZIP_EXE%" x python-%PY_VER%-embed-amd64.zip -o"%TARGET_FOLDER%" -y
if errorlevel 1 (
    echo Error: Failed to extract Python ZIP archive.
    exit /b 1
)

:python_extracted
:: Step 1.5: Acquire and Copy Python development files (headers/libs)
    echo DEBUG: Starting Step 1.5 - Acquire Python dev files.
    echo Checking for Python development files (include, libs) in %TARGET_FOLDER%...
    if exist "%TARGET_FOLDER%\include" (
        if exist "%TARGET_FOLDER%\libs" (
            echo Python development files already present in %TARGET_FOLDER%. Skipping acquisition.
            goto skip_python_dev_acquisition
        )
    )

    echo Python development files not found or incomplete in %TARGET_FOLDER%. Attempting to download and extract.
    REM NuGet CPython package is a plain ZIP (unlike the NSIS .exe whose internal CAB
    REM structure 7-Zip cannot recurse into reliably). It contains tools\include, tools\libs, etc.
    set "PYTHON_INSTALLER_URL=https://www.nuget.org/api/v2/package/python/%PY_VER%"
    echo DEBUG: PYTHON_INSTALLER_URL set to [%PYTHON_INSTALLER_URL%]
    set "PYTHON_INSTALLER_EXE=python-%PY_VER%-nuget.zip"
    echo DEBUG: PYTHON_INSTALLER_EXE set to [%PYTHON_INSTALLER_EXE%]
    
    REM Define path for temporary extraction directory next to the script
    set "TEMP_PYTHON_EXTRACT_DIR=%~dp0temp_python_extract"
    echo DEBUG: TEMP_PYTHON_EXTRACT_DIR set to [%TEMP_PYTHON_EXTRACT_DIR%]

    echo DEBUG: Checking if installer [%PYTHON_INSTALLER_EXE%] exists locally.
    
     if exist "%PYTHON_INSTALLER_EXE%" (
        echo Using existing local installer: %PYTHON_INSTALLER_EXE%.
        goto :Installer_Ready
    )

    echo Downloading Python installer (%PYTHON_INSTALLER_EXE%)...
    curl -fL --retry 3 -o "%PYTHON_INSTALLER_EXE%" "%PYTHON_INSTALLER_URL%"
    if errorlevel 1 (
        echo Error: Failed to download Python installer from %PYTHON_INSTALLER_URL%.
        del "%PYTHON_INSTALLER_EXE%" >nul 2>&1
        exit /b 1
    )
    echo DEBUG: Download complete.

:Installer_Ready
    echo DEBUG: Installer is ready.

    echo DEBUG: Proceeding to extract 'Include' and 'libs' from Python installer.
    if exist "%TEMP_PYTHON_EXTRACT_DIR%" (
        echo DEBUG: Removing existing temporary extraction directory: %TEMP_PYTHON_EXTRACT_DIR%
        rd /s /q "%TEMP_PYTHON_EXTRACT_DIR%"
        if errorlevel 1 (
            echo WARNING: Could not remove existing temp directory %TEMP_PYTHON_EXTRACT_DIR%. This might cause issues.
        )
    )
    echo DEBUG: Creating temporary extraction directory: %TEMP_PYTHON_EXTRACT_DIR%
    mkdir "%TEMP_PYTHON_EXTRACT_DIR%"
    if errorlevel 1 (
        echo Failed to create temporary directory: %TEMP_PYTHON_EXTRACT_DIR%
        if "%KEEP_INSTALLER%"=="" if exist "%PYTHON_INSTALLER_EXE%" del "%PYTHON_INSTALLER_EXE%" >nul 2>&1
        exit /b 1
    )
    
    echo DEBUG: Attempting 7-Zip extraction from [%PYTHON_INSTALLER_EXE%] to [%TEMP_PYTHON_EXTRACT_DIR%].
    REM NuGet package is a standard ZIP; extract everything (tools\include, tools\libs, etc.)
    "%SEVENZIP_EXE%" x "%PYTHON_INSTALLER_EXE%" -o"%TEMP_PYTHON_EXTRACT_DIR%" -r -y
    if errorlevel 1 (
        echo Error: Failed to extract NuGet package %PYTHON_INSTALLER_EXE% using 7-Zip.
        exit /b 1
    )
    echo DEBUG: 7-Zip extraction complete.

    if not exist "%TEMP_PYTHON_EXTRACT_DIR%\tools\include" (
        echo Error: 'tools\include' not found after NuGet extraction.
        echo Contents of '%TEMP_PYTHON_EXTRACT_DIR%':
        dir "%TEMP_PYTHON_EXTRACT_DIR%"
        if exist "%TEMP_PYTHON_EXTRACT_DIR%" rd /s /q "%TEMP_PYTHON_EXTRACT_DIR%" >nul 2>&1
        exit /b 1
    )
    if not exist "%TEMP_PYTHON_EXTRACT_DIR%\tools\libs" (
        echo Error: 'tools\libs' not found after NuGet extraction.
        echo Contents of '%TEMP_PYTHON_EXTRACT_DIR%':
        dir "%TEMP_PYTHON_EXTRACT_DIR%"
        if exist "%TEMP_PYTHON_EXTRACT_DIR%" rd /s /q "%TEMP_PYTHON_EXTRACT_DIR%" >nul 2>&1
        exit /b 1
    )

    echo DEBUG: 'include' and 'libs' found in NuGet tools\ directory.

    echo Copying Python development files into %TARGET_FOLDER%...
    xcopy /E /Y /I "%TEMP_PYTHON_EXTRACT_DIR%\tools\include" "%TARGET_FOLDER%\include\"
    if errorlevel 1 (
        echo Error copying include files.
        if exist "%TEMP_PYTHON_EXTRACT_DIR%" rd /s /q "%TEMP_PYTHON_EXTRACT_DIR%" >nul 2>&1
        exit /b 1
    )
    xcopy /E /Y /I "%TEMP_PYTHON_EXTRACT_DIR%\tools\libs" "%TARGET_FOLDER%\libs\"
    if errorlevel 1 (
        echo Error copying libs files.
        if exist "%TEMP_PYTHON_EXTRACT_DIR%" rd /s /q "%TEMP_PYTHON_EXTRACT_DIR%" >nul 2>&1
        exit /b 1
    )

    if exist "%TEMP_PYTHON_EXTRACT_DIR%\tools\Lib\venv" (
        echo Copying venv module into embedded Python...
        xcopy /E /Y /I "%TEMP_PYTHON_EXTRACT_DIR%\tools\Lib\venv" "%TARGET_FOLDER%\Lib\venv\"
    ) else (
        echo [WARN] venv module not found in NuGet package - skipping.
    )

    :: Copy Tkinter DLLs and Tcl runtime (optional - only if present)
    echo Copying Tkinter libraries...
    if exist "%TEMP_PYTHON_EXTRACT_DIR%\tools\DLLs\_tkinter.pyd" xcopy /Y "%TEMP_PYTHON_EXTRACT_DIR%\tools\DLLs\_tkinter.pyd" "%TARGET_FOLDER%\DLLs\" >nul
    if exist "%TEMP_PYTHON_EXTRACT_DIR%\tools\DLLs\tcl86t.dll"   xcopy /Y "%TEMP_PYTHON_EXTRACT_DIR%\tools\DLLs\tcl86t.dll"   "%TARGET_FOLDER%\DLLs\" >nul
    if exist "%TEMP_PYTHON_EXTRACT_DIR%\tools\DLLs\tk86t.dll"    xcopy /Y "%TEMP_PYTHON_EXTRACT_DIR%\tools\DLLs\tk86t.dll"    "%TARGET_FOLDER%\DLLs\" >nul
    if exist "%TEMP_PYTHON_EXTRACT_DIR%\tools\tcl" (
        xcopy /E /Y /I "%TEMP_PYTHON_EXTRACT_DIR%\tools\tcl" "%TARGET_FOLDER%\tcl\"
    )
    
    echo Tcl/Tk successfully integrated into embedded Python.
    echo Python development files acquired and copied successfully.
    
    REM Cleanup
    echo Cleaning up temporary Python installer files...
    if exist "%TEMP_PYTHON_EXTRACT_DIR%" (
        echo DEBUG: Removing temporary extraction directory: %TEMP_PYTHON_EXTRACT_DIR%
        rd /s /q "%TEMP_PYTHON_EXTRACT_DIR%"
    )
    if "%KEEP_INSTALLER%"=="" (
        if exist "%PYTHON_INSTALLER_EXE%" (
             echo DEBUG: Deleting downloaded installer: %PYTHON_INSTALLER_EXE%
             REM del "%PYTHON_INSTALLER_EXE%" >nul 2>&1
        )
    ) else (
        echo Kept %PYTHON_INSTALLER_EXE% as KEEP_INSTALLER variable was set.
    )

:skip_python_dev_acquisition


:: Step 2: Use sed to uncomment "import site" in the ._pth file
echo Modifying python._pth to enable site imports...
for %%f in ("%TARGET_FOLDER%\*._pth") do (
    powershell -NoProfile -Command "$p = '%%~ff'; (Get-Content $p) -replace '^#import site', 'import site' | Set-Content -Encoding ascii $p"
    if errorlevel 1 exit /b 1
)
copy /Y "%CURRENT_FOLDER%env\windows\portable_sitecustomize.py" "%TARGET_FOLDER%\sitecustomize.py" >nul
if errorlevel 1 exit /b 1

:: Step 2.5: Keep pip temp/cache files off C: (torch wheel alone is ~2.9 GB, full install ~20 GB)
set "PIP_WORK_DIR=%CURRENT_FOLDER%.pip_work"
set "TEMP=%PIP_WORK_DIR%\tmp"
set "TMP=%PIP_WORK_DIR%\tmp"
set "PIP_CACHE_DIR=%PIP_WORK_DIR%\cache"
if not exist "%TEMP%" mkdir "%TEMP%"
if not exist "%PIP_CACHE_DIR%" mkdir "%PIP_CACHE_DIR%"
echo !ESC![36mpip TEMP folder: %TEMP%!ESC![0m
echo !ESC![36mpip cache folder: %PIP_CACHE_DIR%!ESC![0m

set "MIN_FREE_GB=25"
set "PKG_DRIVE=%CURRENT_FOLDER:~0,1%"
set "FREE_GB="
for /f %%g in ('powershell -NoProfile -Command "[math]::Floor((Get-PSDrive -Name '%PKG_DRIVE%').Free/1GB)"') do set "FREE_GB=%%g"
if defined FREE_GB (
    echo [INFO] Free space on %PKG_DRIVE%: !FREE_GB! GB
    if !FREE_GB! LSS %MIN_FREE_GB% (
        echo !ESC![31mError: at least %MIN_FREE_GB% GB free are required on %PKG_DRIVE%: to install the dependencies.!ESC![0m
        exit /b 1
    )
) else (
    echo [WARN] Could not determine free space on %PKG_DRIVE%:
)

:: Step 3: Copy get-pip.py to the target folder
echo Copying get-pip.py into the %TARGET_FOLDER% folder...
if not exist "get-pip.py" (
    echo Downloading get-pip.py...
    curl -fL --retry 3 -o get-pip.py https://bootstrap.pypa.io/get-pip.py
    if errorlevel 1 ( echo Error downloading get-pip.py. & exit /b 1)
)
copy /Y get-pip.py "%TARGET_FOLDER%\"
if errorlevel 1 ( echo Error copying get-pip.py. & exit /b 1)

:: Step 4: Run get-pip.py using the embedded python
echo Installing pip...
pushd "%TARGET_FOLDER%"
python.exe get-pip.py
if errorlevel 1 (
    echo Error: pip installation failed.
    popd
    exit /b 1
)
popd

:: Step 5: Add ./%TARGET_FOLDER%/Scripts to system PATH
echo Adding %TARGET_FOLDER%\Scripts to system PATH...
echo Adding %TARGET_FOLDER% and %TARGET_FOLDER%\Scripts to the session PATH...
set "PY_ABS_PATH=%TARGET_FOLDER%"
set "PY_SCRIPTS_ABS_PATH=%TARGET_FOLDER%\Scripts"


echo !ESC![32mPython executable location: %PY_ABS_PATH%!ESC![0m
echo !ESC![32mScripts location: %PY_SCRIPTS_ABS_PATH%!ESC![0m

REM Prepend both directories to the PATH. This is crucial for build tools like meson.
set "PATH=%PY_ABS_PATH%;%PY_SCRIPTS_ABS_PATH%;!PATH!"
echo PATH updated for this session.
::set PATH=%PY_SCRIPTS_ABS_PATH%;%PATH%
if errorlevel 1 (
    echo Warning: Could not update system PATH. Please add "%PY_SCRIPTS%" manually.
)

:: Step 6: Check pip version
echo Verifying pip installation...
"%TARGET_FOLDER%\python.exe" -m pip --version
if errorlevel 1 (
    echo Error: pip is not working correctly.
    exit /b 1
)

:: Step 6.1: Upgrading pip version (Using the pip now in PATH)
echo !ESC![31mPreinstallations: Upgrading pip, setuptools, wheel...!ESC![0m
"%TARGET_FOLDER%\python.exe" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo Error: pip is not working correctly.
    exit /b 1
)

:: --- Step 6.2: Install CUDA PyTorch and other dependencies ---
echo !ESC![31mInstalling CUDA-enabled PyTorch and dependencies...!ESC![0m

if not exist "%CURRENT_FOLDER%requirements\windows.txt" (
    echo Error: requirements\windows.txt file not found.
    exit /b 1
)


"%TARGET_FOLDER%\python.exe" -m pip install --no-cache-dir -r "%CURRENT_FOLDER%requirements\windows.txt"
if errorlevel 1 (
    echo Error installing PyTorch / dependencies
    exit /b 1
)



"%TARGET_FOLDER%\python.exe" -m pip check
if errorlevel 1 exit /b 1

:: --- Step 6.5: Install YOLOX (Megvii) from GitHub, same commit as the Dockerfile ---
:: --no-deps: its requirements pin thop 0.1.1 and
:: onnx-simplifier==0.4.10 (no wheel for Python 3.12). loguru/tabulate come from requirements.txt.
:: Installed after "pip check" because pip check then reports those two missing deps.
:: On Windows YOLOX does not precompile FastCOCOEval (JIT at runtime, falls back to pycocotools).
set "YOLOX_COMMIT=6ddff4824372906469a7fae2dc3206c7aa4bbaee"
set "YOLOX_SRC=%PIP_WORK_DIR%\YOLOX"
echo !ESC![31mInstalling YOLOX (%YOLOX_COMMIT%)...!ESC![0m
where git >nul 2>&1
if errorlevel 1 (
    echo Error: git not found. It is required to install YOLOX.
    exit /b 1
)
if exist "%YOLOX_SRC%" rd /s /q "%YOLOX_SRC%"
git clone https://github.com/Megvii-BaseDetection/YOLOX.git "%YOLOX_SRC%"
if errorlevel 1 (
    echo Error cloning YOLOX.
    exit /b 1
)
git -C "%YOLOX_SRC%" checkout %YOLOX_COMMIT%
if errorlevel 1 (
    echo Error checking out YOLOX commit %YOLOX_COMMIT%.
    exit /b 1
)
"%TARGET_FOLDER%\python.exe" -m pip install --no-deps --no-build-isolation "%YOLOX_SRC%"
if errorlevel 1 (
    echo Error installing YOLOX
    exit /b 1
)
rd /s /q "%YOLOX_SRC%"
"%TARGET_FOLDER%\python.exe" -c "import yolox, thop, loguru, tabulate; import yolox.exp; print('YOLOX', yolox.__version__, 'OK')"
if errorlevel 1 (
    echo Error: YOLOX import check failed.
    exit /b 1
)

:: --- Step 6.6: patched rf-detr (RFDETRPoly) + STAMP + ONNX Runtime with CUDA ---
:: requirements\windows.txt installs rfdetr 1.11.1 from PyPI for its dependencies; RFDETRPoly only exists in
:: roboflow/rf-detr d5069fc4 + patches\rf-detr\*.patch, which scripts\setup_rfdetr.bat clones into third_party\rf-detr.
if not exist "%CURRENT_FOLDER%third_party\rf-detr\pyproject.toml" (
    call "%CURRENT_FOLDER%scripts\setup_rfdetr.bat"
    if errorlevel 1 (
        echo Error preparing third_party\rf-detr
        exit /b 1
    )
)
echo !ESC![31mInstalling the patched rf-detr in editable mode...!ESC![0m
"%TARGET_FOLDER%\python.exe" -m pip install --no-cache-dir -e "%CURRENT_FOLDER%third_party\rf-detr[plus,train,onnx]"
if errorlevel 1 (
    echo Error installing third_party\rf-detr
    exit /b 1
)
echo !ESC![31mInstalling STAMP in editable mode (no dependencies)...!ESC![0m
"%TARGET_FOLDER%\python.exe" -m pip install --no-cache-dir --no-deps -e "%CURRENT_FOLDER%."
if errorlevel 1 (
    echo Error installing STAMP
    exit /b 1
)
:: onnxruntime (CPU, pulled by rfdetr[onnx]) and onnxruntime-gpu share the onnxruntime/ package:
:: remove the CPU one and install the GPU one with --no-deps (numpy stays at 1.26.4). It uses the CUDA 12 /
:: cuDNN 9 DLLs shipped with torch. Repeat these two commands if a later pip install brings onnxruntime back.
echo !ESC![31mReplacing onnxruntime with onnxruntime-gpu...!ESC![0m
"%TARGET_FOLDER%\python.exe" -m pip uninstall -y onnxruntime
"%TARGET_FOLDER%\python.exe" -m pip install --no-cache-dir --no-deps -r "%CURRENT_FOLDER%requirements\onnxruntime-gpu.txt"
if errorlevel 1 (
    echo Error installing onnxruntime-gpu
    exit /b 1
)
"%TARGET_FOLDER%\python.exe" -c "import torch, onnxruntime as o; p = o.get_available_providers(); print(o.__version__, p); assert 'CUDAExecutionProvider' in p"
if errorlevel 1 (
    echo Error: onnxruntime-gpu has no CUDAExecutionProvider.
    exit /b 1
)

:: --- Step 6.7: GStreamer portable copy for tools\video_poly.py (runtime only, ~370 MB) ---
:: The official installer (Inno Setup) is run silently, per user (no admin), into a temporary folder; only the
:: runtime is copied to gstreamer\1.0\msvc_x86_64 (no headers, .lib/.a/.def/.pdb, pkgconfig, cmake or Python
:: bindings), then it is uninstalled again: no files, registry entries or environment variables are left behind.
:: Same result as copying C:\Program Files\gstreamer by hand (1262 files, 271 plugins, checked 2026-12-09).
:: Skipped when the copy already exists: delete the gstreamer folder to reinstall.
set "GST_VER=1.28.1"
set "GST_INSTALLER=gstreamer-1.0-msvc-x86_64-%GST_VER%.exe"
set "GST_URL=https://gstreamer.freedesktop.org/data/pkg/windows/%GST_VER%/msvc/%GST_INSTALLER%"
set "GST_DEST=%CURRENT_FOLDER%gstreamer\1.0\msvc_x86_64"
set "GST_TMP=%PIP_WORK_DIR%\gst_install"
if exist "%GST_DEST%\bin\gst-launch-1.0.exe" (
    echo GStreamer copy already present in %GST_DEST%.
    goto :Gst_Check
)
if exist "%GST_INSTALLER%" (
    echo Using existing local installer: %GST_INSTALLER%.
    goto :Gst_Install
)
echo Downloading GStreamer %GST_VER% installer (~520 MB^)...
curl -fL --retry 3 -o "%GST_INSTALLER%" "%GST_URL%"
if errorlevel 1 (
    echo Error: Failed to download GStreamer from %GST_URL%.
    del "%GST_INSTALLER%" >nul 2>&1
    exit /b 1
)

:Gst_Install
echo !ESC![31mInstalling GStreamer %GST_VER% into a temporary folder...!ESC![0m
if exist "%GST_TMP%" rd /s /q "%GST_TMP%"
:: /TYPE=full: every plugin (x264enc, isomp4, libav...); /CURRENTUSER: no administrator rights needed.
start "" /wait "%GST_INSTALLER%" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /TYPE=full /DIR="%GST_TMP%"
if not exist "%GST_TMP%\bin\gst-launch-1.0.exe" (
    echo Error: the GStreamer installer did not create %GST_TMP%\bin\gst-launch-1.0.exe.
    exit /b 1
)
robocopy "%GST_TMP%" "%GST_DEST%" /E /NFL /NDL /NJH /NJS /NP ^
    /XF *.lib *.pdb *.a *.def *.pc *.cmake unins000.* ^
    /XD "%GST_TMP%\include" "%GST_TMP%\lib\pkgconfig" "%GST_TMP%\lib\site-packages" "%GST_TMP%\lib\cmake" "%GST_TMP%\share\cmake"
:: robocopy: exit codes below 8 mean success
if errorlevel 8 (
    echo Error copying GStreamer to %GST_DEST%.
    exit /b 1
)
start "" /wait "%GST_TMP%\unins000.exe" /VERYSILENT /SUPPRESSMSGBOXES /NORESTART
if exist "%GST_TMP%" rd /s /q "%GST_TMP%"
:: The plugin registry is rebuilt for the new copy on first use.
if exist "%CURRENT_FOLDER%gstreamer\registry.x86_64-msvc.bin" del "%CURRENT_FOLDER%gstreamer\registry.x86_64-msvc.bin"

:Gst_Check
:: Same environment as video_poly.py: the package copy first, with its own plugin registry.
set "GST_REGISTRY_1_0=%CURRENT_FOLDER%gstreamer\registry.x86_64-msvc.bin"
"%GST_DEST%\bin\gst-inspect-1.0.exe" x264enc >nul 2>&1
if errorlevel 1 (
    echo Error: GStreamer copy in %GST_DEST% has no x264enc plugin.
    exit /b 1
)
"%GST_DEST%\bin\gst-inspect-1.0.exe" mp4mux >nul 2>&1
if errorlevel 1 (
    echo Error: GStreamer copy in %GST_DEST% has no mp4mux plugin.
    exit /b 1
)
set "GST_REGISTRY_1_0="
echo GStreamer %GST_VER% OK (x264enc, mp4mux).

"%TARGET_FOLDER%\python.exe" "%CURRENT_FOLDER%env\windows\verify_portable.py"
if errorlevel 1 (
    echo Error: portable runtime verification failed.
    exit /b 1
)
"%TARGET_FOLDER%\python.exe" -m pip freeze > "%TARGET_FOLDER%\installed-versions.txt"
if errorlevel 1 exit /b 1

:: Step 8: Copy code folder content into the target folder
::echo Copying 'code' folder content into %TARGET_FOLDER%...
::xcopy /E /Y /I code %TARGET_FOLDER%\

:: The pip cache is kept for faster re-runs; delete %PIP_WORK_DIR% to reclaim space.
if exist "%PIP_WORK_DIR%\tmp" rd /s /q "%PIP_WORK_DIR%\tmp"

echo All done! Python and pip are set up.

popd
endlocal
if /i not "%~2"=="--non-interactive" pause
exit /b 0
