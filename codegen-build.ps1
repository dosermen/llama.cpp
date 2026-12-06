# Build llama-server with Vulkan shader codegen (PR #33412) ENABLED.
#
# Why: GGML_VULKAN_CODEGEN silently turns itself off when CMake cannot find a
# linkable shaderc. The resulting binary looks fine, but the generated
# epilogue fusions are absent (about -8% of decode graph time, no error).
# This script points CMake at the MinGW-built shaderc, sets
# GGML_VK_REQUIRE_CODEGEN=1 so configure FAILS instead of degrading, and then
# verifies the define really landed in build.ninja.
#
# Rebuild shaderc itself: powershell -File F:\AI\OLAMA\logs\build-shaderc.ps1
# ASCII only, PS 5.1 compatible.

$ErrorActionPreference = 'Stop'

$root    = 'F:\AI\OLAMA\llama.cpp'
$build   = Join-Path $root 'build'
$exe     = Join-Path $build 'bin\llama-server.exe'
$ninja   = Join-Path $build 'build.ninja'

$glslc   = 'F:/AI/build/shaderc/out/glslc/glslc.exe'
$shaderc = 'F:/AI/build/shaderc/out/libshaderc/libshaderc_combined.a'
$inc     = 'F:/AI/build/shaderc/libshaderc/include'

foreach ($p in @($glslc, $shaderc, ($inc + '/shaderc/shaderc.hpp'))) {
  if (-not (Test-Path $p)) {
    Write-Output ('CODEGEN-BUILD: missing ' + $p)
    Write-Output 'CODEGEN-BUILD: run: powershell -NoProfile -ExecutionPolicy Bypass -File F:\AI\OLAMA\logs\build-shaderc.ps1'
    exit 2
  }
}

$env:GGML_VK_REQUIRE_CODEGEN = '1'

Write-Output 'CODEGEN-BUILD: configuring'
& cmake -S $root -B $build `
  "-DGGML_VULKAN_SHADERC_GLSLC=$glslc" `
  "-DGGML_VULKAN_SHADERC_LIBRARY=$shaderc" `
  "-DGGML_VULKAN_SHADERC_INCLUDE_DIR=$inc"
if ($LASTEXITCODE -ne 0) {
  Write-Output 'CODEGEN-BUILD: configure failed (codegen is required and was not found)'
  exit 1
}

Write-Output 'CODEGEN-BUILD: building'
& cmake --build $build --target llama-server -j 8
if ($LASTEXITCODE -ne 0) {
  Write-Output 'CODEGEN-BUILD: build failed, retrying once (MinGW .rsrc merge quirk)'
  & cmake --build $build --target llama-server -j 8
  if ($LASTEXITCODE -ne 0) {
    Write-Output 'CODEGEN-BUILD: build failed'
    exit 1
  }
}

if (-not (Test-Path $ninja)) {
  Write-Output ('CODEGEN-BUILD: missing ' + $ninja)
  exit 1
}
$hit = Select-String -Path $ninja -Pattern 'GGML_VULKAN_CODEGEN' -SimpleMatch -Quiet
if (-not $hit) {
  Write-Output 'CODEGEN-BUILD: build.ninja has no GGML_VULKAN_CODEGEN, codegen is OFF'
  exit 3
}

if (-not (Test-Path $exe)) {
  Write-Output ('CODEGEN-BUILD: missing ' + $exe)
  exit 1
}
$size = (Get-Item $exe).Length
if ($size -lt 75000000) {
  Write-Output ('CODEGEN-BUILD: llama-server.exe is only ' + $size + ' bytes, shaderc is probably not linked')
  exit 4
}

Write-Output ('CODEGEN-BUILD: OK (llama-server.exe ' + $size + ' bytes)')
exit 0
