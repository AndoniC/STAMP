@echo off
:: Clone roboflow/rf-detr at the base commit and apply the STAMP patches (RFDETRPoly) into third_party\rf-detr.
:: Usage (from anywhere):  scripts\setup_rfdetr.bat
:: Needs git in PATH. Run again after deleting third_party\rf-detr to start from scratch.
setlocal
set "RFDETR_URL=https://github.com/roboflow/rf-detr.git"
set "RFDETR_COMMIT=d5069fc42be5d4e88465c9f13d3f8202395a0f64"
for %%i in ("%~dp0..") do set "ROOT=%%~fi"
set "DEST=%ROOT%\third_party\rf-detr"

if exist "%DEST%\pyproject.toml" (
    echo third_party\rf-detr already exists; delete it to recreate it.
    exit /b 0
)
where git >nul 2>&1 || ( echo Error: git not found in PATH. & exit /b 1 )

git clone "%RFDETR_URL%" "%DEST%" || exit /b 1
git -C "%DEST%" checkout -q -b stamp-ground-polygon %RFDETR_COMMIT% || exit /b 1
:: git am keeps the four patches as commits; the identity is only needed to record them.
git -C "%DEST%" -c user.name=stamp -c user.email=stamp@localhost am --quiet "%ROOT%\patches\rf-detr\0001-feat-datasets-option-to-keep-keypoints-moved-outside.patch" "%ROOT%\patches\rf-detr\0002-feat-models-RFDETRPoly-ground-footprint-polygon-vari.patch" "%ROOT%\patches\rf-detr\0003-feat-visualize-ground-footprint-polygon-helpers-for-.patch" "%ROOT%\patches\rf-detr\0004-feat-models-RFDETRPoly-size-variants-Nano-Small-Medi.patch" || exit /b 1
git -C "%DEST%" log --oneline -5
echo Patched rf-detr ready in %DEST%
endlocal
